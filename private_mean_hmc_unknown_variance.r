#!/usr/bin/env Rscript
# FULL DATA AUGMENTATION, HMC/NUTS via cmdstanr; unknown variance + TWO DP moments.
#
# Exactly matches gaussian_mean_unknown_variance_two_moments_gibbs.R:
#   theta ~ Normal(0, s0_sq)
#   sigma2 ~ Inv-Gamma(ig_shape, ig_scale), E[sigma2] = s0_sq * ratio
#   x_i | theta, sigma2 ~ Normal(theta, sigma2)
#   u_i = clamp(x_i, -C, C)
#   sdp = (mean(u), mean(u^2)) + N_2(0, gaussian_sd^2 * I_2)
#   delta = 1 / n^2; sensitivity bound = sqrt(4*C^2 + C^4) / n
#
# The two statistics use ONE Gaussian mechanism and ONE (epsilon,delta)
# privacy budget. Stan samples the FULL augmented posterior, not a CLT
# approximation. Model files must reside beside this R script.
#
# USAGE (same first 9 positional arguments as the Gibbs two-moment script):
# Rscript gaussian_mean_unknown_variance_two_moments_stan.R \
#   ratio epsilon n C [n_reps=10] [ig_shape=3] [n_iter=5000] \
#   [burn_in=1000] [seed=2026] [n_chains=1] [truth_mode=fixed] \
#   [calibration=classic] [parameterization=centered] [adapt_delta=0.95] \
#   [max_treedepth=12]
#
# Examples:
# Rscript gaussian_mean_unknown_variance_two_moments_stan.R 0.1 0.3 100 1
# Rscript gaussian_mean_unknown_variance_two_moments_stan.R 0.1 2 100 1 10 3 5000 1000 2026 1 fixed analytic centered
# Rscript gaussian_mean_unknown_variance_two_moments_stan.R 0.1 0.3 100 1 10 3 5000 1000 2026 4 fixed classic noncentered
#
# Using the SAME first 9 args, truth_mode and calibration as the Gibbs script
# generates the SAME simulated datasets / noisy releases for each rep.
#
# Models:
# centered:     x_i is a parameter; x_i | theta,sigma2 ~ Normal(theta,sigma2)
# noncentered:  x_i = theta + sqrt(sigma2) z_i; z_i ~ Normal(0,1)
#
# For epsilon > 1 prefer calibration='analytic' instead of 'classic'.

packages <- c("cmdstanr", "posterior", "coda")
missing_packages <- packages[!vapply(packages, requireNamespace,
                                      logical(1), quietly = TRUE)]
if (length(missing_packages)) {
  stop("Please install required R packages: ",
       paste(missing_packages, collapse = ", "))
}
suppressPackageStartupMessages(library(cmdstanr))

clamp <- function(x, C) pmax(-C, pmin(C, x))
rinvgamma <- function(n, shape, scale) 1 / rgamma(n, shape = shape, rate = scale)
dinvgamma <- function(x, shape, scale) {
  ans <- numeric(length(x))
  positive <- is.finite(x) & x > 0
  ans[positive] <- exp(shape * log(scale) - lgamma(shape) -
                         (shape + 1) * log(x[positive]) - scale / x[positive])
  ans
}

# Copied from the corresponding Gibbs script to preserve its calibration.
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

# R script and Stan files can be run from any working directory.
get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) != 1L) {
    stop("Please execute using Rscript, e.g. Rscript path/to/script.R ...")
  }
  dirname(normalizePath(sub("^--file=", "", file_arg[[1L]]), mustWork = TRUE))
}

# Same ESS definition as the Gibbs script: coda::effectiveSize.
# For multiple chains we sum the per-chain effective sample sizes;
# do NOT concatenate chains and pretend the result is one stationary chain.
coda_ess <- function(draws, parameter) {
  n_chains <- dim(draws)[2L]
  chain_objects <- lapply(seq_len(n_chains), function(k) {
    coda::mcmc(as.numeric(draws[, k, parameter]))
  })
  if (length(chain_objects) == 1L) {
    as.numeric(coda::effectiveSize(chain_objects[[1L]]))
  } else {
    as.numeric(coda::effectiveSize(do.call(coda::mcmc.list, chain_objects)))
  }
}

# Gather sampler diagnostics per chain, for clear divergences / treedepth reporting.
get_sampler_diagnostics <- function(fit, max_treedepth) {
  samplers <- fit$sampler_diagnostics(inc_warmup = FALSE, format = "draws_df")
  divergences <- sum(samplers$divergent__)
  treedepth_hits <- sum(samplers$treedepth__ >= max_treedepth)
  acceptance <- mean(samplers$accept_stat__)
  list(divergences = as.integer(divergences),
       treedepth_hits = as.integer(treedepth_hits),
       mean_accept_stat = acceptance)
}

create_diagnostic_plots <- function(diagnostic, ig_shape, ig_scale, filename) {
  if (is.null(diagnostic)) return(invisible(NULL))
  d <- diagnostic
  pdf(filename, width = 13, height = 11)
  on.exit(dev.off(), add = TRUE)
  par(mfrow = c(3, 3), mar = c(4, 4, 3, 1))

  plot(d$theta_samples, type = "l", col = "steelblue",
       main = "Theta trace (all post-warmup draws)",
       xlab = "Draw index", ylab = expression(theta))
  abline(h = d$true_theta, col = "firebrick", lty = 2, lwd = 2)

  plot(d$sigma2_samples, type = "l", col = "steelblue",
       main = "Variance trace (all post-warmup draws)",
       xlab = "Draw index", ylab = expression(sigma^2))
  abline(h = d$true_sigma2, col = "firebrick", lty = 2, lwd = 2)

  plot(d$clipped_mean_samples, type = "l", col = "darkorchid",
       main = "Clipped mean trace", xlab = "Draw index",
       ylab = "mean(clamp(x))")
  abline(h = d$sdp[1L], col = "darkorange", lty = 2, lwd = 2)
  abline(h = d$true_moments[1L], col = "firebrick", lty = 3, lwd = 2)

  plot(d$clipped_second_samples, type = "l", col = "darkorchid",
       main = "Clipped second-moment trace", xlab = "Draw index",
       ylab = "mean(clamp(x)^2)")
  abline(h = d$sdp[2L], col = "darkorange", lty = 2, lwd = 2)
  abline(h = d$true_moments[2L], col = "firebrick", lty = 3, lwd = 2)

  acf(d$theta_samples, lag.max = min(100L, length(d$theta_samples) - 1L),
      main = "Theta ACF")
  acf(d$sigma2_samples, lag.max = min(100L, length(d$sigma2_samples) - 1L),
      main = "Variance ACF")

  hist(d$sigma2_samples, breaks = 35, freq = FALSE,
       col = "lightsteelblue", border = "white",
       xlab = expression(sigma^2), main = "Variance posterior vs prior")
  x_max <- max(pretty(c(d$sigma2_samples, d$true_sigma2)))
  xx <- seq(max(.Machine$double.eps, x_max / 10000), x_max, length.out = 500L)
  lines(xx, dinvgamma(xx, ig_shape, ig_scale), col = "darkgreen", lwd = 2)
  abline(v = d$true_sigma2, col = "firebrick", lty = 2, lwd = 2)
  legend("topright", c("Prior", "True variance"),
         col = c("darkgreen", "firebrick"), lty = 2, bty = "n", cex = 0.75)

  hist(d$theta_samples, breaks = 35, freq = FALSE,
       col = "lightsteelblue", border = "white",
       main = "Theta posterior", xlab = expression(theta))
  abline(v = d$true_theta, col = "firebrick", lty = 2, lwd = 2)

  plot(d$theta_samples, d$sigma2_samples, pch = 16, cex = 0.25,
       col = grDevices::adjustcolor("steelblue", alpha.f = 0.25),
       main = "Theta / variance dependence",
       xlab = expression(theta), ylab = expression(sigma^2))
  invisible(filename)
}

run_single_rep <- function(rep_idx, rep_seed, compiled_model, n, C,
                           s0_sq, ig_shape, ig_scale, prior_mean_sigma2,
                           gaussian_sd, n_iter, burn_in, n_chains,
                           truth_mode, adapt_delta, max_treedepth) {
  # SAME data generator and rep_seed as the Gibbs script.
  set.seed(rep_seed)
  true_theta <- rnorm(1L, 0, sqrt(s0_sq))
  true_sigma2 <- if (truth_mode == "fixed") prior_mean_sigma2 else
    rinvgamma(1L, ig_shape, ig_scale)
  x_true <- rnorm(n, true_theta, sqrt(true_sigma2))
  clipped_true <- clamp(x_true, C)
  true_moments <- c(mean(clipped_true), mean(clipped_true^2))
  sdp <- true_moments + rnorm(2L, mean = 0, sd = gaussian_sd)

  stan_data <- list(n = n, sdp = as.vector(sdp), s0_sq = s0_sq,
                    ig_shape = ig_shape, ig_scale = ig_scale,
                    gaussian_sd = gaussian_sd, C = C)
  parameters_to_save <- c("theta", "sigma2", "clipped_mean",
                          "clipped_second_moment")

  # Includes warmup, excludes one-time C++ compilation; analogous to Gibbs
  # timing of the sampling step only. Multiple chains may execute concurrently.
  # n_iter counts warmup (rstan convention), so sampling = n_iter - burn_in.
  elapsed <- system.time({
    fit <- compiled_model$sample(
      data = stan_data,
      iter_warmup = burn_in, iter_sampling = n_iter - burn_in,
      chains = n_chains, parallel_chains = n_chains,
      seed = as.integer(rep_seed),
      adapt_delta = adapt_delta, max_treedepth = max_treedepth,
      refresh = 0, show_messages = FALSE
    )
  })[["elapsed"]]
  if (any(fit$return_codes() != 0L)) stop("CmdStan sampling failed")
  # The CSVs hold all n latent draws; delete them once the summaries are read.
  on.exit(unlink(fit$output_files()), add = TRUE)

  # draws_array: iteration x chain x variable, chains kept in draw order.
  draws <- fit$draws(variables = parameters_to_save, inc_warmup = FALSE,
                     format = "draws_array")
  theta_samples <- as.numeric(draws[, , "theta"])
  sigma2_samples <- as.numeric(draws[, , "sigma2"])
  clipped_mean_samples <- as.numeric(draws[, , "clipped_mean"])
  clipped_second_samples <- as.numeric(draws[, , "clipped_second_moment"])

  theta_ci <- as.numeric(quantile(theta_samples, c(0.025, 0.975)))
  sigma2_ci <- as.numeric(quantile(sigma2_samples, c(0.025, 0.975)))
  theta_ess <- coda_ess(draws, "theta")
  sigma2_ess <- coda_ess(draws, "sigma2")
  clipped_mean_ess <- coda_ess(draws, "clipped_mean")
  clipped_second_ess <- coda_ess(draws, "clipped_second_moment")
  diag <- get_sampler_diagnostics(fit, max_treedepth)
  rhat_of <- function(parameter) {
    posterior::rhat(posterior::extract_variable_matrix(draws, parameter))
  }
  rhat_theta <- if (n_chains > 1L) rhat_of("theta") else NA_real_
  rhat_sigma2 <- if (n_chains > 1L) rhat_of("sigma2") else NA_real_

  metrics <- data.frame(
    rep = rep_idx,
    true_theta = true_theta,
    true_sigma2 = true_sigma2,
    true_clipped_mean = true_moments[1L],
    true_clipped_second_moment = true_moments[2L],
    sdp_mean = sdp[1L],
    sdp_second_moment = sdp[2L],
    theta_coverage = as.numeric(true_theta >= theta_ci[1L] &&
                                  true_theta <= theta_ci[2L]),
    sigma2_coverage = as.numeric(true_sigma2 >= sigma2_ci[1L] &&
                                   true_sigma2 <= sigma2_ci[2L]),
    theta_ess = theta_ess,
    sigma2_ess = sigma2_ess,
    clipped_mean_ess = clipped_mean_ess,
    clipped_second_moment_ess = clipped_second_ess,
    runtime = as.numeric(elapsed),
    theta_ess_per_second = theta_ess / max(as.numeric(elapsed), .Machine$double.eps),
    sigma2_ess_per_second = sigma2_ess / max(as.numeric(elapsed), .Machine$double.eps),
    divergences = diag$divergences,
    treedepth_hits = diag$treedepth_hits,
    mean_accept_stat = diag$mean_accept_stat,
    rhat_theta = rhat_theta,
    rhat_sigma2 = rhat_sigma2,
    theta_post_mean = mean(theta_samples),
    sigma2_post_mean = mean(sigma2_samples)
  )

  cat(sprintf(paste0("Rep %02d: theta cov=%d ESS=%.1f /s=%.2f; ",
                     "sigma2 cov=%d ESS=%.1f /s=%.2f; ",
                     "time=%.2fs div=%d treehits=%d\n"),
              rep_idx, metrics$theta_coverage, metrics$theta_ess,
              metrics$theta_ess_per_second, metrics$sigma2_coverage,
              metrics$sigma2_ess, metrics$sigma2_ess_per_second,
              metrics$runtime, metrics$divergences, metrics$treedepth_hits))

  list(metrics = metrics,
       diagnostic = if (rep_idx == 1L)
         list(theta_samples = theta_samples, sigma2_samples = sigma2_samples,
              clipped_mean_samples = clipped_mean_samples,
              clipped_second_samples = clipped_second_samples,
              true_theta = true_theta, true_sigma2 = true_sigma2,
              true_moments = true_moments, sdp = sdp)
       else NULL)
}

run_stan_study <- function(ratio_value, epsilon, n, C, n_reps = 10L,
                           ig_shape = 3, n_iter = 5000L, burn_in = 1000L,
                           seed = 2026L, n_chains = 1L, truth_mode = "fixed",
                           calibration = "classic", parameterization = "centered",
                           adapt_delta = 0.95, max_treedepth = 12L) {
  s0_sq <- 1
  prior_mean_sigma2 <- s0_sq * ratio_value
  ig_scale <- (ig_shape - 1) * prior_mean_sigma2
  delta <- 1 / n^2
  sensitivity_mean <- 2 * C / n
  sensitivity_second_moment <- C^2 / n
  sensitivity_l2 <- sqrt(sensitivity_mean^2 + sensitivity_second_moment^2)
  gaussian_sd <- gaussian_noise_sd(sensitivity_l2, epsilon, delta, calibration)

  outdir <- "results_unknown_variance_two_moments_stan"
  dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
  tag <- sprintf("stan_%s_ratio%s_eps%s_n%d_C%s_a%s_%s_%s",
                 parameterization, format(ratio_value, scientific = FALSE),
                 format(epsilon, scientific = FALSE), n,
                 format(C, scientific = FALSE),
                 format(ig_shape, scientific = FALSE), truth_mode, calibration)
  prefix <- file.path(outdir, tag)

  cat(sprintf(paste0("Stan: %s, ratio=%g eps=%g delta=%g n=%d C=%g\n",
                     "IG(a=%g,b=%g), E[sigma2]=%g, truth_mode=%s\n",
                     "joint sensitivity=%.8g, Gaussian SD=%.8g (%s)\n",
                     "reps=%d chains=%d iterations=%d warmup=%d\n"),
              parameterization, ratio_value, epsilon, delta, n, C,
              ig_shape, ig_scale, prior_mean_sigma2, truth_mode,
              sensitivity_l2, gaussian_sd, calibration,
              n_reps, n_chains, n_iter, burn_in))

  stan_file <- file.path(get_script_dir(), sprintf(
    "gaussian_mean_unknown_variance_two_moments_%s.stan", parameterization))
  if (!file.exists(stan_file)) stop("Stan model not found: ", stan_file)
  cat("Compiling Stan model once: ", stan_file, "\n", sep = "")
  # Reuses the executable beside the .stan file when it is up to date.
  compiled_model <- cmdstanr::cmdstan_model(stan_file)

  # EXACTLY the same replicate seeds as the Gibbs script, so the releases
  # match when ratio, epsilon, n, C, ig_shape, truth_mode, calibration, seed,
  # and n_reps are equal.
  set.seed(seed)
  rep_seeds <- sample.int(.Machine$integer.max, n_reps)

  metric_rows <- vector("list", n_reps)
  first_diagnostic <- NULL
  for (rep_idx in seq_len(n_reps)) {
    result <- tryCatch(
      run_single_rep(rep_idx, rep_seeds[rep_idx], compiled_model, n, C,
                     s0_sq, ig_shape, ig_scale, prior_mean_sigma2, gaussian_sd,
                     n_iter, burn_in, n_chains, truth_mode, adapt_delta,
                     max_treedepth),
      error = function(e) {
        warning(sprintf("Stan replicate %d failed: %s", rep_idx, conditionMessage(e)))
        NULL
      }
    )
    if (is.null(result)) next
    metric_rows[[rep_idx]] <- result$metrics
    if (is.null(first_diagnostic) && !is.null(result$diagnostic)) {
      first_diagnostic <- result$diagnostic
    }
  }
  good <- !vapply(metric_rows, is.null, logical(1))
  if (!any(good)) stop("All Stan replications failed. No summary was saved.")
  replicate_metrics <- do.call(rbind, metric_rows[good])

  safe_mean <- function(x) mean(x, na.rm = TRUE)
  results <- list(
    # Backward-compatible metrics, matching the existing Gibbs outputs.
    coverage = safe_mean(replicate_metrics$theta_coverage),
    ess = safe_mean(replicate_metrics$theta_ess),
    runtime = safe_mean(replicate_metrics$runtime),
    ess_per_second = safe_mean(replicate_metrics$theta_ess) /
                     safe_mean(replicate_metrics$runtime),
    theta_coverage = safe_mean(replicate_metrics$theta_coverage),
    sigma2_coverage = safe_mean(replicate_metrics$sigma2_coverage),
    theta_ess = safe_mean(replicate_metrics$theta_ess),
    sigma2_ess = safe_mean(replicate_metrics$sigma2_ess),
    clipped_mean_ess = safe_mean(replicate_metrics$clipped_mean_ess),
    clipped_second_moment_ess = safe_mean(replicate_metrics$clipped_second_moment_ess),
    theta_ess_per_second = safe_mean(replicate_metrics$theta_ess) /
                           safe_mean(replicate_metrics$runtime),
    sigma2_ess_per_second = safe_mean(replicate_metrics$sigma2_ess) /
                            safe_mean(replicate_metrics$runtime),
    divergences = sum(replicate_metrics$divergences),
    treedepth_hits = sum(replicate_metrics$treedepth_hits),
    replicate_metrics = replicate_metrics,
    ratio_value = ratio_value, epsilon = epsilon, n = n, C = C,
    s0_sq = s0_sq, ig_shape = ig_shape, ig_scale = ig_scale,
    prior_mean_sigma2 = prior_mean_sigma2,
    sensitivity_mean = sensitivity_mean,
    sensitivity_second_moment = sensitivity_second_moment,
    sensitivity_l2 = sensitivity_l2, gaussian_sd = gaussian_sd,
    delta = delta, calibration = calibration, truth_mode = truth_mode,
    parameterization = parameterization,
    n_reps = n_reps, n_success = sum(good), n_failed = sum(!good),
    n_iter = n_iter, burn_in = burn_in, seed = seed, n_chains = n_chains,
    adapt_delta = adapt_delta, max_treedepth = max_treedepth,
    diagnostic_file = if (!is.null(first_diagnostic))
      paste0(prefix, "_diagnostics.pdf") else NA_character_
  )

  if (!is.null(first_diagnostic)) {
    create_diagnostic_plots(first_diagnostic, ig_shape, ig_scale,
                            results$diagnostic_file)
  }
  results_summary <- list(
    method = paste0("full_clamp_two_moments_stan_", parameterization),
    epsilon = epsilon, ratio_value = ratio_value, n = n, C = C,
    results = replicate_metrics, summary = results,
    n_reps = n_reps, seeds = rep_seeds,
    # The full latent (n-dimensional) trajectories are intentionally omitted.
    theta_samples_list = if (!is.null(first_diagnostic))
      list(first_diagnostic$theta_samples) else list(),
    sigma2_samples_list = if (!is.null(first_diagnostic))
      list(first_diagnostic$sigma2_samples) else list()
  )
  save(results, results_summary, file = paste0(prefix, ".rdata"))
  write.csv(replicate_metrics, paste0(prefix, "_replicates.csv"), row.names = FALSE)

  cat(sprintf(paste0("\nSUMMARY over %d/%d successful reps:\n",
                     "Theta:  coverage=%.3f ESS=%.1f ESS/sec=%.2f\n",
                     "Sigma2: coverage=%.3f ESS=%.1f ESS/sec=%.2f\n",
                     "Mean runtime=%.2fs; divergences=%d; treedepth hits=%d\n",
                     "Output prefix: %s\n"),
              sum(good), n_reps,
              results$theta_coverage, results$theta_ess,
              results$theta_ess_per_second,
              results$sigma2_coverage, results$sigma2_ess,
              results$sigma2_ess_per_second,
              results$runtime, results$divergences, results$treedepth_hits,
              prefix))
  invisible(results)
}

# CLI
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(i, default, convert) {
  if (length(args) < i) default else convert(args[[i]])
}
if (length(args) < 4L) {
  stop(paste0("Usage: Rscript gaussian_mean_unknown_variance_two_moments_stan.R ",
              "ratio epsilon n C [n_reps=10] [ig_shape=3] [n_iter=5000] ",
              "[burn_in=1000] [seed=2026] [n_chains=1] [truth_mode=fixed] ",
              "[calibration=classic] [parameterization=centered] ",
              "[adapt_delta=0.95] [max_treedepth=12]"))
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
n_chains <- get_arg(10L, 1L, as.integer)
truth_mode <- get_arg(11L, "fixed", as.character)
calibration <- get_arg(12L, "classic", as.character)
parameterization <- get_arg(13L, "centered", as.character)
adapt_delta <- get_arg(14L, 0.95, as.numeric)
max_treedepth <- get_arg(15L, 12L, as.integer)

if (!is.finite(ratio_value) || ratio_value <= 0 ||
    !is.finite(epsilon) || epsilon <= 0 ||
    is.na(n) || n < 2L || !is.finite(C) || C <= 0 ||
    is.na(n_reps) || n_reps < 1L ||
    !is.finite(ig_shape) || ig_shape <= 1 ||
    is.na(n_iter) || n_iter < 3L ||
    is.na(burn_in) || burn_in < 0L || burn_in >= n_iter - 1L ||
    is.na(seed) || seed < 1L || is.na(n_chains) || n_chains < 1L ||
    !(truth_mode %in% c("fixed", "prior")) ||
    !(calibration %in% c("classic", "analytic")) ||
    !(parameterization %in% c("centered", "noncentered")) ||
    !is.finite(adapt_delta) || adapt_delta <= 0 || adapt_delta >= 1 ||
    is.na(max_treedepth) || max_treedepth < 1L) {
  stop("Invalid arguments: require ratio>0, epsilon>0, n>=2, C>0, ",
       "n_reps>=1, ig_shape>1, 0<=burn_in<n_iter-1, seed>=1, ",
       "n_chains>=1, truth_mode=fixed/prior, calibration=classic/analytic, ",
       "parameterization=centered/noncentered, adapt_delta in (0,1).")
}

run_stan_study(ratio_value, epsilon, n, C, n_reps, ig_shape,
               n_iter, burn_in, seed, n_chains, truth_mode,
               calibration, parameterization, adapt_delta, max_treedepth)
