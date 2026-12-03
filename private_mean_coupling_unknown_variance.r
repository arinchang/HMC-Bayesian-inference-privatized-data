#!/usr/bin/env Rscript
# Gaussian mean model with UNKNOWN observation variance and TWO DP moments.
# Data augmentation + Gibbs/MH sampler for a joint Gaussian-mechanism release.
#
# Model:
#   theta          ~ Normal(0, s0_sq)
#   sigma2         ~ Inv-Gamma(ig_shape, ig_scale) [density proportional
#                     to (sigma2)^(-a-1) exp(-b/sigma2)]
#   x_i | theta,s2 ~ Normal(theta, sigma2)
#   u_i            = clamp(x_i, -C, C)
#   q(x)           = (mean(u_i), mean(u_i^2))
#   sdp | x        ~ N_2(q(x), gaussian_sd^2 * I_2)
#
# Replacement adjacency: change one observation x_i. The two coordinates
# have sensitivities at most 2*C/n and C^2/n. A CONSERVATIVE joint L2
# sensitivity is sqrt(4*C^2 + C^4)/n. Both moments are released jointly
# using one (epsilon,delta) privacy budget, NOT epsilon per coordinate.
#
# Prior E[sigma2] = ig_scale/(ig_shape-1) = s0_sq * ratio_value.
#
# Usage:
# Rscript gaussian_mean_unknown_variance_two_moments_gibbs.R ratio epsilon n C \
#   [n_reps=10] [ig_shape=3] [n_iter=5000] [burn_in=1000] \
#   [seed=2026] [cores=auto] [truth_mode=fixed] [calibration=classic]
#
# Examples:
# Rscript gaussian_mean_unknown_variance_two_moments_gibbs.R 0.1 0.3 100 1.0
# Rscript gaussian_mean_unknown_variance_two_moments_gibbs.R 0.1 2 100 1.0 10 3 5000 1000 2026 4 prior analytic
#
# truth_mode='fixed': sigma2_true = E_prior[sigma2]; comparable to fixed
#                     true variance used in the previous experiments.
# truth_mode='prior': draw sigma2_true from its inverse-gamma prior each rep.
# calibration='classic': match the previous paper's noise multiplier
#                        sqrt(2 log(1.25/delta))/epsilon. The commonly
#                        cited sufficient DP theorem assumes 0<epsilon<=1.
# calibration='analytic': exact Gaussian DP calibration (works for eps>1).
# For a clean known-variance vs unknown-variance comparison, use the SAME
# calibration and same released statistics in both experiments.

required_packages <- c("coda", "foreach", "doParallel")
not_installed <- required_packages[!vapply(required_packages, requireNamespace,
                                            logical(1), quietly = TRUE)]
if (length(not_installed)) {
  stop("Install required R packages first: install.packages(c(",
       paste(sprintf('"%s"', not_installed), collapse = ", "), "))")
}
library(foreach)

clamp <- function(x, C) pmax(-C, pmin(C, x))

# Inv-Gamma(a,b) is parameterized with shape=a and SCALE b, so that
# 1/sigma2 ~ Gamma(shape=a, rate=b).
rinvgamma <- function(n, shape, scale) {
  1 / rgamma(n, shape = shape, rate = scale)
}

dinvgamma <- function(x, shape, scale) {
  ans <- numeric(length(x))
  positive <- is.finite(x) & x > 0
  ans[positive] <- exp(shape * log(scale) - lgamma(shape) -
                         (shape + 1) * log(x[positive]) - scale / x[positive])
  ans
}

# Exact Gaussian mechanism calibration: Gaussian privacy loss yields
# delta(eps,sd) = Phi(D/(2sd) - eps*sd/D)
#               - exp(eps) Phi(-D/(2sd) - eps*sd/D).
# Search the noise sd such that delta(eps,sd) equals the target delta.
gaussian_noise_sd <- function(sensitivity_l2, epsilon, delta,
                              calibration = "classic") {
  classical_sd <- sensitivity_l2 * sqrt(2 * log(1.25 / delta)) / epsilon
  if (calibration == "classic") {
    if (epsilon > 1) {
      warning("Classical Gaussian calibration used at epsilon > 1. ",
              "The familiar sufficient-DP theorem is stated for ",
              "0 < epsilon <= 1; prefer calibration='analytic' here.")
    }
    return(classical_sd)
  }
  if (calibration != "analytic") stop("Unknown Gaussian calibration")

  delta_given_sd <- function(sd) {
    u <- sensitivity_l2 / (2 * sd)
    v <- epsilon * sd / sensitivity_l2
    pnorm(u - v) - exp(epsilon + pnorm(-u - v, log.p = TRUE))
  }
  low <- sensitivity_l2 * 1e-12
  high <- classical_sd
  while (delta_given_sd(high) > delta) {
    high <- 2 * high
    if (!is.finite(high)) stop("Could not bracket analytic Gaussian sd")
  }
  uniroot(function(sd) delta_given_sd(sd) - delta,
          interval = c(low, high), tol = max(high * 1e-12, 1e-14))$root
}

# The conditional densities of theta | x,sigma2 and sigma2 | x,theta are
# conjugate: the DP likelihood depends on x but not on these parameters
# after conditioning on the latent observations.
#
# For latent x_i, propose independently from N(theta,sigma2).
# Since q(x_i*) = p(x_i* | theta,sigma2), its density cancels against
# the corresponding prior-predictive factor in the MH ratio, leaving
# the JOINT two-moment DP likelihood ratio.
run_mcmc <- function(sdp, n, s0_sq, ig_shape, ig_scale, gaussian_sd, C,
                     n_iter = 5000L, burn_in = 1000L,
                     init_sigma2 = ig_scale / (ig_shape - 1)) {
  stopifnot(length(sdp) == 2L, all(is.finite(sdp)), gaussian_sd > 0)

  theta_chain <- numeric(n_iter)
  sigma2_chain <- numeric(n_iter)
  clipped_mean_chain <- numeric(n_iter)
  clipped_second_moment_chain <- numeric(n_iter)

  theta_current <- clamp(sdp[1L], C)
  sigma2_current <- init_sigma2
  x_current <- rep(theta_current, n)

  # Maintain both clipped sums to get O(1) candidate likelihood evaluation.
  clipped_x <- clamp(x_current, C)
  clipped_sum <- sum(clipped_x)
  clipped_sq_sum <- sum(clipped_x^2)
  inv_gaussian_var <- 1 / gaussian_sd^2
  n_accepted <- 0L

  for (iter in seq_len(n_iter)) {
    # 1. theta | x,sigma2,sdp = theta | x,sigma2
    theta_precision <- 1 / s0_sq + n / sigma2_current
    theta_mean <- (sum(x_current) / sigma2_current) / theta_precision
    theta_current <- rnorm(1L, theta_mean, sd = sqrt(1 / theta_precision))

    # 2. sigma2 | x,theta,sdp = sigma2 | x,theta
    post_shape <- ig_shape + n / 2
    post_scale <- ig_scale + 0.5 * sum((x_current - theta_current)^2)
    sigma2_current <- rinvgamma(1L, post_shape, post_scale)

    # 3. Latent x_i independence-Metropolis updates.
    current_sd <- sqrt(sigma2_current)
    for (i in seq_len(n)) {
      proposed_x <- rnorm(1L, theta_current, current_sd)
      proposed_clip <- clamp(proposed_x, C)
      proposed_sum <- clipped_sum - clipped_x[i] + proposed_clip
      proposed_sq_sum <- clipped_sq_sum - clipped_x[i]^2 + proposed_clip^2

      resid1_current <- sdp[1L] - clipped_sum / n
      resid2_current <- sdp[2L] - clipped_sq_sum / n
      resid1_proposed <- sdp[1L] - proposed_sum / n
      resid2_proposed <- sdp[2L] - proposed_sq_sum / n

      log_alpha <- -0.5 * inv_gaussian_var * (
        resid1_proposed^2 + resid2_proposed^2 -
        resid1_current^2 - resid2_current^2
      )

      if (log(runif(1L)) < log_alpha) {
        x_current[i] <- proposed_x
        clipped_x[i] <- proposed_clip
        clipped_sum <- proposed_sum
        clipped_sq_sum <- proposed_sq_sum
        n_accepted <- n_accepted + 1L
      }
    }

    theta_chain[iter] <- theta_current
    sigma2_chain[iter] <- sigma2_current
    clipped_mean_chain[iter] <- clipped_sum / n
    clipped_second_moment_chain[iter] <- clipped_sq_sum / n
  }

  keep <- seq.int(burn_in + 1L, n_iter)
  theta_samples <- theta_chain[keep]
  sigma2_samples <- sigma2_chain[keep]
  clipped_mean_samples <- clipped_mean_chain[keep]
  clipped_second_samples <- clipped_second_moment_chain[keep]

  list(
    theta = theta_samples,
    sigma2 = sigma2_samples,
    full_theta = theta_chain,
    full_sigma2 = sigma2_chain,
    full_z = clipped_mean_chain,  # Backward-compatible original key
    full_clipped_second_moment = clipped_second_moment_chain,
    theta_mean = mean(theta_samples),
    sigma2_mean = mean(sigma2_samples),
    theta_ci = unname(quantile(theta_samples, c(0.025, 0.975))),
    sigma2_ci = unname(quantile(sigma2_samples, c(0.025, 0.975))),
    theta_ess = as.numeric(coda::effectiveSize(coda::mcmc(theta_samples))),
    sigma2_ess = as.numeric(coda::effectiveSize(coda::mcmc(sigma2_samples))),
    clipped_mean_ess = as.numeric(coda::effectiveSize(coda::mcmc(clipped_mean_samples))),
    clipped_second_moment_ess = as.numeric(coda::effectiveSize(coda::mcmc(clipped_second_samples))),
    x_acceptance = n_accepted / (n_iter * n)
  )
}

# Unlike the unclamped, known-variance model, the marginal theta posterior
# is not Gaussian and has no convenient closed form; use MCMC diagnostics.
create_diagnostic_plots <- function(mcmc_result, true_theta, true_sigma2,
                                    sdp, true_moments, ig_shape, ig_scale,
                                    filename) {
  pdf(filename, width = 13, height = 11)
  on.exit(dev.off(), add = TRUE)
  par(mfrow = c(3, 3), mar = c(4, 4, 3, 1))

  plot(mcmc_result$full_theta, type = "l", col = "steelblue",
       main = "Theta trace", xlab = "Iteration", ylab = expression(theta))
  abline(h = true_theta, col = "firebrick", lty = 2, lwd = 2)

  plot(mcmc_result$full_sigma2, type = "l", col = "steelblue",
       main = "Variance trace", xlab = "Iteration", ylab = expression(sigma^2))
  abline(h = true_sigma2, col = "firebrick", lty = 2, lwd = 2)

  plot(mcmc_result$full_z, type = "l", col = "darkorchid",
       main = "Clipped mean trace", xlab = "Iteration", ylab = "mean(clamp(x))")
  abline(h = sdp[1L], col = "darkorange", lty = 2, lwd = 2)
  abline(h = true_moments[1L], col = "firebrick", lty = 3, lwd = 2)

  plot(mcmc_result$full_clipped_second_moment, type = "l", col = "darkorchid",
       main = "Clipped second-moment trace", xlab = "Iteration",
       ylab = "mean(clamp(x)^2)")
  abline(h = sdp[2L], col = "darkorange", lty = 2, lwd = 2)
  abline(h = true_moments[2L], col = "firebrick", lty = 3, lwd = 2)

  acf(mcmc_result$theta, lag.max = min(100L, length(mcmc_result$theta) - 1L),
      main = "Theta ACF")
  acf(mcmc_result$sigma2, lag.max = min(100L, length(mcmc_result$sigma2) - 1L),
      main = "Variance ACF")

  hist(mcmc_result$sigma2, breaks = 35, freq = FALSE, col = "lightsteelblue",
       border = "white", xlab = expression(sigma^2),
       main = "Variance posterior vs prior")
  x_max <- max(pretty(c(mcmc_result$sigma2, true_sigma2)))
  xx <- seq(max(.Machine$double.eps, x_max / 10000), x_max, length.out = 500L)
  lines(xx, dinvgamma(xx, ig_shape, ig_scale), col = "darkgreen", lwd = 2)
  abline(v = true_sigma2, col = "firebrick", lty = 2, lwd = 2)
  legend("topright", c("Prior", "True variance"),
         col = c("darkgreen", "firebrick"), lty = 2, bty = "n", cex = 0.75)

  hist(mcmc_result$theta, breaks = 35, freq = FALSE, col = "lightsteelblue",
       border = "white", main = "Theta posterior", xlab = expression(theta))
  abline(v = true_theta, col = "firebrick", lty = 2, lwd = 2)

  plot(mcmc_result$theta, mcmc_result$sigma2, pch = 16, cex = 0.25,
       col = grDevices::adjustcolor("steelblue", alpha.f = 0.25),
       main = "Theta / variance dependence",
       xlab = expression(theta), ylab = expression(sigma^2))
  invisible(filename)
}

study_unknown_variance <- function(ratio_value, epsilon, n, C,
                                   n_reps = 10L, ig_shape = 3,
                                   n_iter = 5000L, burn_in = 1000L,
                                   seed = 2026L, cores = NULL,
                                   truth_mode = "fixed", calibration = "classic") {
  s0_sq <- 1
  prior_mean_sigma2 <- s0_sq * ratio_value
  ig_scale <- (ig_shape - 1) * prior_mean_sigma2

  delta <- 1 / n^2
  sensitivity_mean <- 2 * C / n
  sensitivity_second_moment <- C^2 / n
  sensitivity_l2 <- sqrt(sensitivity_mean^2 + sensitivity_second_moment^2)
  gaussian_sd <- gaussian_noise_sd(sensitivity_l2, epsilon, delta, calibration)

  output_dir <- "results_unknown_variance_two_moments"
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  base_name <- sprintf("private_two_moments_hierarchical_ratio%s_eps%s_n%d_C%s_a%s_%s_%s",
                       format(ratio_value, scientific = FALSE),
                       format(epsilon, scientific = FALSE), n,
                       format(C, scientific = FALSE),
                       format(ig_shape, scientific = FALSE), truth_mode,
                       calibration)
  out_prefix <- file.path(output_dir, base_name)

  detected <- parallel::detectCores(logical = TRUE)
  auto_cores <- if (is.na(detected)) 1L else max(1L, detected - 1L)
  if (is.null(cores)) cores <- min(10L, auto_cores)
  cores <- max(1L, min(as.integer(cores), n_reps))

  cat(sprintf(paste0("Ratio=%.4g, eps=%.4g, delta=%.4g, n=%d, C=%.4g\n",
                     "IG(shape=%.4g,scale=%.4g), E[sigma2]=%.4g\n",
                     "Joint L2 sensitivity bound=%.6g, DP sd per moment=%.6g (%s)\n",
                     "truth=%s, workers=%d\n"),
              ratio_value, epsilon, delta, n, C,
              ig_shape, ig_scale, prior_mean_sigma2,
              sensitivity_l2, gaussian_sd, calibration, truth_mode, cores))

  set.seed(seed)
  rep_seeds <- sample.int(.Machine$integer.max, n_reps)

  cl <- parallel::makeCluster(cores)
  on.exit(parallel::stopCluster(cl), add = TRUE)
  doParallel::registerDoParallel(cl)

  all_reps <- foreach::foreach(rep_idx = seq_len(n_reps),
                               .packages = "coda",
                               .export = c("run_mcmc", "clamp", "rinvgamma")) %dopar% {
    set.seed(rep_seeds[rep_idx])

    true_theta <- rnorm(1, 0, sqrt(s0_sq))
    true_sigma2 <- if (truth_mode == "fixed") {
      prior_mean_sigma2
    } else {
      rinvgamma(1L, shape = ig_shape, scale = ig_scale)
    }
    x_true <- rnorm(n, true_theta, sqrt(true_sigma2))
    clipped_true <- clamp(x_true, C)
    true_moments <- c(mean(clipped_true), mean(clipped_true^2))
    sdp <- true_moments + rnorm(2L, mean = 0, sd = gaussian_sd)

    elapsed <- system.time({
      fit <- run_mcmc(
        sdp = sdp, n = n, s0_sq = s0_sq,
        ig_shape = ig_shape, ig_scale = ig_scale,
        gaussian_sd = gaussian_sd, C = C,
        n_iter = n_iter, burn_in = burn_in,
        init_sigma2 = prior_mean_sigma2
      )
    })[["elapsed"]]

    metrics <- data.frame(
      rep = rep_idx,
      true_theta = true_theta,
      true_sigma2 = true_sigma2,
      true_clipped_mean = true_moments[1L],
      true_clipped_second_moment = true_moments[2L],
      sdp_mean = sdp[1L],
      sdp_second_moment = sdp[2L],
      theta_coverage = as.numeric(true_theta >= fit$theta_ci[1L] &&
                                    true_theta <= fit$theta_ci[2L]),
      sigma2_coverage = as.numeric(true_sigma2 >= fit$sigma2_ci[1L] &&
                                     true_sigma2 <= fit$sigma2_ci[2L]),
      theta_ess = fit$theta_ess,
      sigma2_ess = fit$sigma2_ess,
      clipped_mean_ess = fit$clipped_mean_ess,
      clipped_second_moment_ess = fit$clipped_second_moment_ess,
      runtime = as.numeric(elapsed),
      theta_ess_per_second = fit$theta_ess / max(as.numeric(elapsed), .Machine$double.eps),
      sigma2_ess_per_second = fit$sigma2_ess / max(as.numeric(elapsed), .Machine$double.eps),
      x_acceptance = fit$x_acceptance,
      theta_post_mean = fit$theta_mean,
      sigma2_post_mean = fit$sigma2_mean
    )

    list(metrics = metrics,
         diagnostic = if (rep_idx == 1L) {
           list(fit = fit, true_theta = true_theta, true_sigma2 = true_sigma2,
                sdp = sdp, true_moments = true_moments)
         } else NULL)
  }

  replicate_metrics <- do.call(rbind, lapply(all_reps, `[[`, "metrics"))
  diag_rep <- all_reps[[1L]]$diagnostic
  diagnostic_file <- paste0(out_prefix, "_diagnostics.pdf")
  create_diagnostic_plots(diag_rep$fit, diag_rep$true_theta,
                          diag_rep$true_sigma2, diag_rep$sdp,
                          diag_rep$true_moments, ig_shape, ig_scale,
                          diagnostic_file)

  # Preserve original keys for existing theta coverage / ESS/sec heatmaps.
  results <- list(
    coverage = mean(replicate_metrics$theta_coverage),
    ess = mean(replicate_metrics$theta_ess),
    runtime = mean(replicate_metrics$runtime),
    ess_per_second = mean(replicate_metrics$theta_ess) /
                     mean(replicate_metrics$runtime),
    theta_coverage = mean(replicate_metrics$theta_coverage),
    sigma2_coverage = mean(replicate_metrics$sigma2_coverage),
    theta_ess = mean(replicate_metrics$theta_ess),
    sigma2_ess = mean(replicate_metrics$sigma2_ess),
    clipped_mean_ess = mean(replicate_metrics$clipped_mean_ess),
    clipped_second_moment_ess = mean(replicate_metrics$clipped_second_moment_ess),
    theta_ess_per_second = mean(replicate_metrics$theta_ess) /
                           mean(replicate_metrics$runtime),
    sigma2_ess_per_second = mean(replicate_metrics$sigma2_ess) /
                            mean(replicate_metrics$runtime),
    x_acceptance = mean(replicate_metrics$x_acceptance),
    replicate_metrics = replicate_metrics,
    ratio_value = ratio_value,
    epsilon = epsilon,
    n = n,
    C = C,
    s0_sq = s0_sq,
    ig_shape = ig_shape,
    ig_scale = ig_scale,
    prior_mean_sigma2 = prior_mean_sigma2,
    sensitivity_mean = sensitivity_mean,
    sensitivity_second_moment = sensitivity_second_moment,
    sensitivity_l2 = sensitivity_l2,
    gaussian_sd = gaussian_sd,
    delta = delta,
    calibration = calibration,
    truth_mode = truth_mode,
    n_reps = n_reps,
    n_iter = n_iter,
    burn_in = burn_in,
    seed = seed,
    diagnostic_file = diagnostic_file
  )

  save(results, file = paste0(out_prefix, ".rdata"))
  write.csv(replicate_metrics, paste0(out_prefix, "_replicates.csv"),
            row.names = FALSE)

  cat(sprintf(paste0("Theta: coverage=%.3f, ESS=%.1f, ESS/sec=%.2f\n",
                     "Sigma2: coverage=%.3f, ESS=%.1f, ESS/sec=%.2f\n",
                     "Mean runtime=%.2fs, latent-x MH acceptance=%.3f\n",
                     "Saved prefix: %s\n"),
              results$theta_coverage, results$theta_ess, results$theta_ess_per_second,
              results$sigma2_coverage, results$sigma2_ess, results$sigma2_ess_per_second,
              results$runtime, results$x_acceptance, out_prefix))
  invisible(results)
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop(paste0("Usage: Rscript gaussian_mean_unknown_variance_two_moments_gibbs.R ",
              "ratio epsilon n C [n_reps=10] [ig_shape=3] [n_iter=5000] ",
              "[burn_in=1000] [seed=2026] [cores=auto] [truth_mode=fixed] ",
              "[calibration=classic]"))
}
get_arg <- function(i, default, converter) {
  if (length(args) < i) default else converter(args[[i]])
}
ratio_value <- get_arg(1L, NA_real_, as.numeric)
epsilon <- get_arg(2L, NA_real_, as.numeric)
n <- get_arg(3L, NA_integer_, as.integer)
C <- get_arg(4L, NA_real_, as.numeric)
n_reps <- get_arg(5L, 10L, as.integer)
ig_shape <- get_arg(6L, 3, as.numeric)
n_iter <- get_arg(7L, 5000L, as.integer)
burn_in <- get_arg(8L, 1000L, as.integer)
seed <- get_arg(9L, 2026L, as.integer)
cores <- get_arg(10L, NULL, as.integer)
truth_mode <- get_arg(11L, "fixed", as.character)
calibration <- get_arg(12L, "classic", as.character)

if (!is.finite(ratio_value) || ratio_value <= 0 ||
    !is.finite(epsilon) || epsilon <= 0 ||
    is.na(n) || n < 2L || !is.finite(C) || C <= 0 ||
    is.na(n_reps) || n_reps < 1L ||
    !is.finite(ig_shape) || ig_shape <= 1 ||
    is.na(n_iter) || n_iter < 3L ||
    is.na(burn_in) || burn_in < 0L || burn_in >= n_iter - 1L ||
    is.na(seed) || seed < 1L ||
    (!is.null(cores) && (is.na(cores) || cores < 1L)) ||
    !(truth_mode %in% c("fixed", "prior")) ||
    !(calibration %in% c("classic", "analytic"))) {
  stop("Invalid arguments. Need ratio>0, eps>0, n>=2, C>0, ",
       "n_reps>=1, ig_shape>1, 0<=burn_in<n_iter-1, seed>=1, ",
       "cores>=1 (if given), truth_mode in {fixed,prior}, ",
       "calibration in {classic,analytic}.")
}

study_unknown_variance(ratio_value, epsilon, n, C,
                       n_reps, ig_shape, n_iter, burn_in,
                       seed, cores, truth_mode, calibration)
