#!/usr/bin/env Rscript
# Gaussian mean model with UNKNOWN observation variance and TWO DP moments.
# Non-centered Metropolis-within-Gibbs for a joint Gaussian-mechanism release.
# Coordinates: eta=log(sigma2), z_i~N(0,1), x_i=theta+exp(eta/2)*z_i.
# Target (up to constants):
# -theta^2/(2*s0_sq) - ig_shape*eta - ig_scale*exp(-eta)
# -sum(z^2)/2 -sum((sdp-q(theta+exp(eta/2)*z))^2)/(2*gaussian_sd^2).
# The +eta Jacobian for sigma2=exp(eta) IS included above.
# The x -> z Jacobian cancels the Normal likelihood's sigma^(-n) factor.
# Theta and eta use scalar random-walk MH, tuned ONLY during burn-in.
# Each z_i uses an independent standard Normal proposal; prior terms cancel.
# Each sweep costs O((mh_steps_theta + mh_steps_log_sigma2 + 1)*n).
# By default, take 5 sequential MH proposals for each global parameter.
# Save one draw after both global blocks and one complete latent-z sweep.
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
# Rscript gaussian_unknown_variance_noncentered_gibbs.R ratio epsilon n C \
#   [n_reps=10] [ig_shape=3] [n_iter=5000] [burn_in=1000] \
#   [seed=2026] [cores=auto] [truth_mode=fixed] [calibration=analytic] [step_theta=0.5] [step_log_sigma2=0.3] [mh_steps_theta=5] [mh_steps_log_sigma2=5]
#
# Examples:
# Rscript gaussian_unknown_variance_noncentered_gibbs.R 0.1 0.3 100 1.0
# Rscript gaussian_unknown_variance_noncentered_gibbs.R 0.1 2 100 1.0 10 3 5000 1000 2026 4 prior analytic
#
# truth_mode='fixed': sigma2_true = E_prior[sigma2]; comparable to fixed
#                     true variance used in the previous experiments.
# truth_mode='prior': draw sigma2_true from its inverse-gamma prior each rep.
# calibration='classic': optional legacy comparison (rejects epsilon>1).
#                        Uses the noise multiplier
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

# Analytic Gaussian calibration by log-domain bisection in t=sd/sensitivity.
gaussian_noise_sd <- function(sensitivity_l2, epsilon, delta,
                              calibration = "analytic") {
  stopifnot(is.finite(sensitivity_l2), sensitivity_l2 > 0,
            is.finite(epsilon), epsilon > 0, is.finite(delta), delta > 0, delta < 1)
  if (calibration == "classic") {
    if (epsilon > 1) stop("Use analytic calibration for epsilon > 1")
    return(sensitivity_l2 * sqrt(2 * log(1.25 / delta)) / epsilon)
  }
  if (calibration != "analytic") stop("Unknown calibration")
  log_delta <- function(t) {
    a <- pnorm(1/(2*t) - epsilon*t, log.p = TRUE)
    b <- epsilon + pnorm(-1/(2*t) - epsilon*t, log.p = TRUE)
    if (is.infinite(a) && a < 0) return(-Inf)
    a + log(-expm1(min(0, b-a)))
  }
  lo <- 0; hi <- 1
  while (log_delta(hi) > log(delta)) {
    hi <- 2*hi
    if (!is.finite(hi)) stop("Could not bracket noise scale")
  }
  for (k in seq_len(2000L)) {
    mid <- lo + (hi-lo)/2
    if (log_delta(mid) > log(delta)) lo <- mid else hi <- mid
    if (hi-lo <= 1e-12*hi) break
  }
  if (hi-lo > 1e-12*hi) stop("Noise calibration did not converge")
  sd <- sensitivity_l2 * hi * (1+1e-12)
  if (!is.finite(sd) || sd <= 0) stop("Invalid noise scale")
  sd
}

# All updates condition on the non-centered coordinates, not fixed x.
run_mcmc <- function(sdp, n, s0_sq, ig_shape, ig_scale, gaussian_sd, C,
                     n_iter = 5000L, burn_in = 1000L,
                     init_sigma2 = ig_scale / (ig_shape - 1),
                     step_theta = 0.5, step_log_sigma2 = 0.3,
                     mh_steps_theta = 5L, mh_steps_log_sigma2 = 5L) {
  stopifnot(length(mh_steps_theta) == 1L, is.finite(mh_steps_theta),
            mh_steps_theta >= 1, mh_steps_theta == floor(mh_steps_theta),
            length(mh_steps_log_sigma2) == 1L, is.finite(mh_steps_log_sigma2),
            mh_steps_log_sigma2 >= 1,
            mh_steps_log_sigma2 == floor(mh_steps_log_sigma2))
  stopifnot(length(sdp) == 2L, all(is.finite(sdp)), gaussian_sd > 0,
            init_sigma2 > 0, step_theta > 0, step_log_sigma2 > 0,
            burn_in >= 0, n_iter > burn_in + 1)
  theta_chain <- sigma2_chain <- clipped_mean_chain <-
    clipped_second_moment_chain <- numeric(n_iter)
  theta_current <- clamp(sdp[1L], C)
  eta_current <- log(init_sigma2)
  z_current <- rnorm(n)
  clipped_x <- clamp(theta_current + exp(eta_current/2)*z_current, C)
  clipped_sum <- sum(clipped_x)
  clipped_sq_sum <- sum(clipped_x^2)
  log_dp <- function(s1, s2) {
    -0.5 * sum(((sdp - c(s1, s2)/n)/gaussian_sd)^2)
  }
  # log p(eta) includes the Jacobian d(sigma2)/d(eta)=exp(eta).
  log_eta_prior <- function(eta) {
    if (!is.finite(eta) || !is.finite(exp(eta)) || exp(eta) == 0)
      return(-Inf)
    -ig_shape*eta - ig_scale*exp(-eta)
  }
  ll_current <- log_dp(clipped_sum, clipped_sq_sum)
  if (!is.finite(ll_current)) stop("Nonfinite initial DP log likelihood")
  log_step_theta <- log(step_theta)
  log_step_eta <- log(step_log_sigma2)
  accepted <- c(theta=0, log_sigma2=0, z=0)
  t_start <- proc.time()[["elapsed"]]

  for (iter in seq_len(n_iter)) {
    theta_accepts <- 0L
    for (mh in seq_len(mh_steps_theta)) {
      # 1. theta random-walk update: z and eta stay fixed, all x change.
      theta_star <- rnorm(1L, theta_current, exp(log_step_theta))
      clip_star <- clamp(theta_star + exp(eta_current/2)*z_current, C)
      sum_star <- sum(clip_star); sq_star <- sum(clip_star^2)
      ll_star <- log_dp(sum_star, sq_star)
      log_alpha <- ll_star - ll_current -
        (theta_star^2 - theta_current^2)/(2*s0_sq)
      accept_theta <- is.finite(log_alpha) && log(runif(1L)) < log_alpha
      if (accept_theta) {
        theta_current <- theta_star
        clipped_x <- clip_star; clipped_sum <- sum_star; clipped_sq_sum <- sq_star
        ll_current <- ll_star
      }
      theta_accepts <- theta_accepts + accept_theta
    }

    eta_accepts <- 0L
    for (mh in seq_len(mh_steps_log_sigma2)) {
      # 2. log variance random-walk update, with transformed IG prior.
      eta_star <- rnorm(1L, eta_current, exp(log_step_eta))
      accept_eta <- FALSE
      lp_star <- log_eta_prior(eta_star)
      if (is.finite(lp_star)) {
        clip_star <- clamp(theta_current + exp(eta_star/2)*z_current, C)
        sum_star <- sum(clip_star); sq_star <- sum(clip_star^2)
        ll_star <- log_dp(sum_star, sq_star)
        log_alpha <- ll_star - ll_current + lp_star - log_eta_prior(eta_current)
        accept_eta <- is.finite(log_alpha) && log(runif(1L)) < log_alpha
        if (accept_eta) {
          eta_current <- eta_star
          clipped_x <- clip_star; clipped_sum <- sum_star; clipped_sq_sum <- sq_star
          ll_current <- ll_star
        }
      }
      eta_accepts <- eta_accepts + accept_eta
    }

    # 3. Independence MH for each z_i, proposing from its N(0,1) prior.
    current_sd <- exp(eta_current/2)
    for (i in seq_len(n)) {
      z_star <- rnorm(1L)
      proposed_clip <- clamp(theta_current + current_sd*z_star, C)
      proposed_sum <- clipped_sum - clipped_x[i] + proposed_clip
      proposed_sq_sum <- clipped_sq_sum - clipped_x[i]^2 + proposed_clip^2
      ll_star <- log_dp(proposed_sum, proposed_sq_sum)
      log_alpha <- ll_star - ll_current
      if (is.finite(log_alpha) && log(runif(1L)) < log_alpha) {
        z_current[i] <- z_star
        clipped_x[i] <- proposed_clip
        clipped_sum <- proposed_sum; clipped_sq_sum <- proposed_sq_sum
        ll_current <- ll_star
        if (iter > burn_in) accepted["z"] <- accepted["z"] + 1
      }
    }
    if (iter <= burn_in) {
      # Tune once per sweep using each block's acceptance fraction.
      # Proposal scales remain fixed within each block and after burn-in.
      gain <- (iter + 10)^(-0.6)
      log_step_theta <- min(5, max(-15, log_step_theta + gain*(theta_accepts/mh_steps_theta-0.44)))
      log_step_eta <- min(3, max(-15, log_step_eta + gain*(eta_accepts/mh_steps_log_sigma2-0.44)))
    } else {
      accepted["theta"] <- accepted["theta"] + theta_accepts
      accepted["log_sigma2"] <- accepted["log_sigma2"] + eta_accepts
    }
    # Recompute sums to prevent accumulated rounding drift.
    clipped_sum <- sum(clipped_x); clipped_sq_sum <- sum(clipped_x^2)
    ll_current <- log_dp(clipped_sum, clipped_sq_sum)
    theta_chain[iter] <- theta_current
    sigma2_chain[iter] <- exp(eta_current)
    clipped_mean_chain[iter] <- clipped_sum/n
    clipped_second_moment_chain[iter] <- clipped_sq_sum/n
  }
  sampling_runtime <- proc.time()[["elapsed"]] - t_start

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
    # Compatibility key: this is z-update acceptance, not a centered x proposal.
    x_acceptance = unname(accepted["z"] / ((n_iter-burn_in)*n)),
    z_acceptance = unname(accepted["z"] / ((n_iter-burn_in)*n)),
    theta_acceptance = unname(accepted["theta"] / ((n_iter-burn_in)*mh_steps_theta)),
    log_sigma2_acceptance = unname(accepted["log_sigma2"] / ((n_iter-burn_in)*mh_steps_log_sigma2)),
    final_step_theta = exp(log_step_theta),
    final_step_log_sigma2 = exp(log_step_eta),
    mh_steps_theta = mh_steps_theta,
    mh_steps_log_sigma2 = mh_steps_log_sigma2,
    sampling_runtime = sampling_runtime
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
                                   truth_mode = "fixed", calibration = "analytic",
                                   step_theta = 0.5, step_log_sigma2 = 0.3,
                     mh_steps_theta = 5L, mh_steps_log_sigma2 = 5L) {
  stopifnot(is.finite(mh_steps_theta), mh_steps_theta >= 1,
            mh_steps_theta == floor(mh_steps_theta),
            is.finite(mh_steps_log_sigma2), mh_steps_log_sigma2 >= 1,
            mh_steps_log_sigma2 == floor(mh_steps_log_sigma2))
  s0_sq <- 1
  prior_mean_sigma2 <- s0_sq * ratio_value
  ig_scale <- (ig_shape - 1) * prior_mean_sigma2

  delta <- 1 / n^2
  sensitivity_mean <- 2 * C / n
  sensitivity_second_moment <- C^2 / n
  sensitivity_l2 <- sqrt(sensitivity_mean^2 + sensitivity_second_moment^2)
  gaussian_sd <- gaussian_noise_sd(sensitivity_l2, epsilon, delta, calibration)

  output_dir <- "results_unknown_variance_two_moments_noncentered"
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  base_name <- sprintf("private_two_moments_hierarchical_ratio%s_eps%s_n%d_C%s_a%s_%s_%s",
                       format(ratio_value, scientific = FALSE),
                       format(epsilon, scientific = FALSE), n,
                       format(C, scientific = FALSE),
                       format(ig_shape, scientific = FALSE), truth_mode,
                       calibration)
  out_prefix <- file.path(output_dir, paste0(base_name, "_noncentered_mhTheta",
                                               mh_steps_theta, "_mhLogSigma2",
                                               mh_steps_log_sigma2))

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

  cat(sprintf("MH proposals per sweep: theta=%d, log(sigma2)=%d\n",
              mh_steps_theta, mh_steps_log_sigma2))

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
        init_sigma2 = prior_mean_sigma2,
        step_theta = step_theta, step_log_sigma2 = step_log_sigma2,
        mh_steps_theta = mh_steps_theta, mh_steps_log_sigma2 = mh_steps_log_sigma2
      )
    })[["elapsed"]]

    # ESS and quantiles are outside this sampling-only runtime.
    # It includes burn-in and adaptation; compare with the same timing in HMC.
    total_runtime <- elapsed
    elapsed <- fit$sampling_runtime
    metrics <- data.frame(
      rep = rep_idx,
      mh_steps_theta = mh_steps_theta,
      mh_steps_log_sigma2 = mh_steps_log_sigma2,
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
      z_acceptance = fit$z_acceptance,
      theta_acceptance = fit$theta_acceptance,
      log_sigma2_acceptance = fit$log_sigma2_acceptance,
      final_step_theta = fit$final_step_theta,
      final_step_log_sigma2 = fit$final_step_log_sigma2,
      total_runtime = total_runtime,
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
    parameterization = "noncentered",
    sampler = "Metropolis-within-Gibbs",
    mh_steps_theta = mh_steps_theta,
    mh_steps_log_sigma2 = mh_steps_log_sigma2,
    step_theta = step_theta,
    step_log_sigma2 = step_log_sigma2,
    theta_acceptance = mean(replicate_metrics$theta_acceptance),
    log_sigma2_acceptance = mean(replicate_metrics$log_sigma2_acceptance),
    z_acceptance = mean(replicate_metrics$z_acceptance),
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
                     "Mean runtime=%.2fs, latent-z MH acceptance=%.3f\n",
                     "Saved prefix: %s\n"),
              results$theta_coverage, results$theta_ess, results$theta_ess_per_second,
              results$sigma2_coverage, results$sigma2_ess, results$sigma2_ess_per_second,
              results$runtime, results$x_acceptance, out_prefix))
  invisible(results)
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop(paste0("Usage: Rscript gaussian_unknown_variance_noncentered_gibbs.R ",
              "ratio epsilon n C [n_reps=10] [ig_shape=3] [n_iter=5000] ",
              "[burn_in=1000] [seed=2026] [cores=auto] [truth_mode=fixed] ",
              "[calibration=analytic] [step_theta=0.5] [step_log_sigma2=0.3] [mh_steps_theta=5] [mh_steps_log_sigma2=5]"))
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
calibration <- get_arg(12L, "analytic", as.character)
step_theta <- get_arg(13L, 0.5, as.numeric)
step_log_sigma2 <- get_arg(14L, 0.3, as.numeric)
mh_steps_theta <- get_arg(15L, 5L, as.numeric)
mh_steps_log_sigma2 <- get_arg(16L, 5L, as.numeric)

if (!is.finite(mh_steps_theta) || mh_steps_theta < 1 ||
    mh_steps_theta != floor(mh_steps_theta) ||
    !is.finite(mh_steps_log_sigma2) || mh_steps_log_sigma2 < 1 ||
    mh_steps_log_sigma2 != floor(mh_steps_log_sigma2) ||
    !is.finite(step_theta) || step_theta <= 0 ||
    !is.finite(step_log_sigma2) || step_log_sigma2 <= 0 ||
    !is.finite(ratio_value) || ratio_value <= 0 ||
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
       "calibration in {classic,analytic}, positive proposal scales, ",
       "mh_steps_theta and mh_steps_log_sigma2 positive integers.")
}

study_unknown_variance(ratio_value, epsilon, n, C,
                       n_reps, ig_shape, n_iter, burn_in,
                       seed, cores, truth_mode, calibration,
                       step_theta, step_log_sigma2,
                       mh_steps_theta, mh_steps_log_sigma2)
