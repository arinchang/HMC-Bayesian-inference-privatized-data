# =============================================================================
# Stan driver for DP Bayesian linear regression -- full hierarchical model,
# fully non-centered Gaussian parameterization.
#
# Model:
#   x_i | mu, Phi          ~ N_p(mu, Phi^{-1})
#   y_i | x_i, beta, tau   ~ N((1, x_i)' beta, sigma_sq), sigma_sq = 1/tau
#
# Non-centered variables:
#   beta_raw, mu_raw, x0_raw, y_raw are independent standard normals.
#   beta, mu, x0, and y_lat are deterministic transformations.
#
# Files needed in the same directory:
#   linreg_private_hierarch_noncentered.stan
#
# Usage:
#   Rscript private_hmc_linreg_stan_hierarch_noncentered.R \
#     <epsilon> <n> <C> <true_sigma_sq> [n_chains]
# =============================================================================

suppressPackageStartupMessages({
  library(cmdstanr)
  library(coda)
})

# Analytic Gaussian mechanism: Balle and Wang (2018), Theorem 8.
# sensitivity is a GLOBAL L2 bound for the entire released vector.
# Solve in t = sigma / sensitivity, keeping the feasible upper endpoint.
analytic_gaussian_sigma <- function(epsilon, delta, sensitivity,
                                    rel_tol = 1e-12) {
  scalar_finite <- function(x) length(x) == 1L && is.finite(x)
  if (!scalar_finite(epsilon) || epsilon < 0 ||
      !scalar_finite(delta) || delta <= 0 || delta >= 1 ||
      !scalar_finite(sensitivity) || sensitivity < 0 ||
      !scalar_finite(rel_tol) || rel_tol <= 0 || rel_tol >= 1)
    stop("Require epsilon >= 0, 0 < delta < 1, sensitivity >= 0, and 0 < rel_tol < 1.")
  if (sensitivity == 0) return(0)

  log_privacy_delta <- function(t) {
    a <- 1 / (2 * t) - epsilon * t
    b <- -1 / (2 * t) - epsilon * t
    log_a <- pnorm(a, log.p = TRUE)
    log_b <- epsilon + pnorm(b, log.p = TRUE)
    if (is.infinite(log_a) && log_a < 0) return(-Inf)
    # Stable log(exp(log_a) - exp(log_b)); avoid exp(epsilon).
    log_a + log(-expm1(min(0, log_b - log_a)))
  }

  lo <- 0
  hi <- 1
  target <- log(delta)
  while (log_privacy_delta(hi) > target) {
    hi <- 2 * hi
    if (!is.finite(hi)) stop("Could not bracket Gaussian noise scale.")
  }
  for (iteration in seq_len(2000L)) {
    mid <- lo + (hi - lo) / 2
    if (log_privacy_delta(mid) > target) lo <- mid else hi <- mid
    if (hi - lo <= rel_tol * hi) break
  }
  if (hi - lo > rel_tol * hi) stop("Gaussian calibration did not converge.")
  sigma <- sensitivity * hi * (1 + 1e-12)
  if (!is.finite(sigma) || sigma <= 0) stop("Invalid calibrated noise scale.")
  sigma
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop(paste(
    "Usage: Rscript private_hmc_linreg_stan_hierarch_noncentered.R",
    "<epsilon> <n> <C> <true_sigma_sq> [n_chains]"
  ))
}

epsilon_arg       <- as.numeric(args[1])
n_arg             <- as.integer(args[2])
C_arg             <- as.numeric(args[3])
true_sigma_sq_arg <- as.numeric(args[4])
n_chains          <- if (length(args) >= 5L) as.integer(args[5]) else 10L

if (!is.finite(epsilon_arg) || epsilon_arg <= 0) stop("epsilon must be positive.")
if (is.na(n_arg) || n_arg < 1L) stop("n must be a positive integer.")
if (!is.finite(C_arg) || C_arg <= 0) stop("C must be positive.")
if (!is.finite(true_sigma_sq_arg) || true_sigma_sq_arg <= 0) {
  stop("true_sigma_sq must be positive.")
}
if (is.na(n_chains) || n_chains < 1L) stop("n_chains must be a positive integer.")

# =============================================================================
# Deterministic per-cell seed.
# This is deliberately identical to the centered driver so that replicate r
# uses the same generated dataset and the same privatized sufficient statistic.
# =============================================================================
cell_base_seed <- function(epsilon, n, true_sigma_sq) {
  eps_vals      <- c(0.1, 0.3, 1.0, 3.0, 10.0)
  n_vals        <- c(100L, 200L, 500L, 1000L, 2000L)
  sigma_sq_vals <- c(10.0, 1.0, 0.1, 0.01)

  eps_idx      <- match(round(epsilon,       4), round(eps_vals,      4))
  n_idx        <- match(as.integer(n),           n_vals)
  sigma_sq_idx <- match(round(true_sigma_sq, 6), round(sigma_sq_vals, 6))

  if (anyNA(c(eps_idx, n_idx, sigma_sq_idx))) {
    stop(sprintf(
      "Unknown grid cell: eps=%g n=%d sigma_sq=%g",
      epsilon, n, true_sigma_sq
    ))
  }

  idx <- (eps_idx - 1L) * 20L + (n_idx - 1L) * 4L + (sigma_sq_idx - 1L)
  30000L + idx * 100L
}

# =============================================================================
# One independently generated privatized dataset and one Stan chain.
# This retains the centered script's terminology and output structure.
# =============================================================================
run_single_rep <- function(epsilon, n, C, true_sigma_sq, seed, stan_model,
                           iter_warmup   = 1000L,
                           iter_sampling = 5000L,
                           adapt_delta   = 0.90,
                           max_treedepth = 12L) {
  set.seed(seed)

  true_tau <- 1 / true_sigma_sq

  p         <- 2L
  true_beta <- c(0, -1, 1)
  true_mu   <- c(-1, 1)
  true_Phi  <- diag(p)

  m_beta   <- rep(0, p + 1L)
  V        <- diag(p + 1L)
  a_tau    <- 2
  b_tau    <- 2
  theta_mu <- rep(0, p)
  Sigma_mu <- diag(p)
  nu_phi   <- 2
  W_phi    <- diag(p)

  L_Sigma_mu <- t(chol(Sigma_mu))

  # Analytic calibration, matching the updated centered and Gibbs drivers.
  # Conservative joint L2 sensitivity under fixed-size replace-one adjacency.
  # Statistics are sums of normalized, clamped records: no division by n.
  d_stat      <- (p + 1L) + 1L + p * (p + 3L) / 2L
  sensitivity <- 2 * sqrt(d_stat)
  delta       <- 1 / n^2
  sigma_dp    <- analytic_gaussian_sigma(epsilon, delta, sensitivity)

  # Generate the same non-private data as the centered driver.
  L_true_cov_x <- t(chol(solve(true_Phi)))
  x0_true <- t(
    true_mu + L_true_cov_x %*% matrix(rnorm(n * p), nrow = p, ncol = n)
  )
  x_true <- cbind(1, x0_true)
  y_true <- rnorm(
    n,
    mean = as.vector(x_true %*% true_beta),
    sd   = 1 / sqrt(true_tau)
  )

  # Compute and privatize the sufficient statistics.
  clamp_fn <- function(x, C) pmax(-C, pmin(C, x))

  x0_tilde <- matrix(clamp_fn(x0_true, C) / C, nrow = n, ncol = p)
  y_tilde  <- clamp_fn(y_true, C) / C
  x_tilde  <- cbind(1, x0_tilde)

  s_Xty <- colSums(x_tilde * y_tilde)
  s_yty <- sum(y_tilde^2)
  XtX   <- crossprod(x_tilde)

  s_XtX <- numeric(0)
  for (r in seq_len(p + 1L)) {
    for (cc in r:(p + 1L)) {
      if (r == 1L && cc == 1L) next
      s_XtX <- c(s_XtX, XtX[r, cc])
    }
  }

  s_true <- c(s_Xty, s_yty, s_XtX)
  stopifnot(length(s_true) == d_stat)
  sdp <- s_true + rnorm(d_stat, mean = 0, sd = sigma_dp)

  stan_data <- list(
    n          = n,
    p          = p,
    d          = d_stat,
    sdp        = sdp,
    C          = C,
    sigma_dp   = sigma_dp,
    m_beta     = m_beta,
    V          = V,
    a_tau      = a_tau,
    b_tau      = b_tau,
    theta_mu   = theta_mu,
    L_Sigma_mu = L_Sigma_mu,
    nu_phi     = nu_phi,
    W_phi      = W_phi
  )

  make_init <- function() {
    # At tau=1, Phi=I, beta_raw=0, and mu_raw=0, the transformations reduce to
    # beta=m_beta, mu=theta_mu, x0=x0_raw, and y_lat=y_raw. Thus these raw-scale
    # initial values match the centered driver's initial latent x0 and y_lat.
    x0_init <- matrix(
      runif(n * p, min = -0.5 * C, max = 0.5 * C),
      nrow = n,
      ncol = p
    )
    y_init <- runif(n, min = -0.5 * C, max = 0.5 * C)

    list(
      tau      = 1.0,
      Phi      = diag(p),
      beta_raw = rep(0, p + 1L),
      mu_raw   = rep(0, p),
      x0_raw   = x0_init,
      y_raw    = y_init
    )
  }

  tstart <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    stan_model$sample(
      data            = stan_data,
      init            = make_init,
      chains          = 1L,
      parallel_chains = 1L,
      iter_warmup     = iter_warmup,
      iter_sampling   = iter_sampling,
      adapt_delta     = adapt_delta,
      max_treedepth   = max_treedepth,
      refresh         = 0L,
      seed            = seed
    ),
    error = function(e) {
      message("  Stan error: ", conditionMessage(e))
      NULL
    }
  )
  runtime <- proc.time()[["elapsed"]] - tstart

  if (is.null(fit)) return(NULL)

  # beta is a transformed parameter, but CmdStan writes it just like an ordinary
  # parameter, so the extraction code matches the centered model.
  beta_draws     <- fit$draws("beta", format = "matrix")
  tau_draws      <- as.vector(fit$draws("tau", format = "matrix"))
  sigma_sq_draws <- 1 / tau_draws

  ess_beta     <- as.numeric(effectiveSize(mcmc(beta_draws)))
  ess_sigma_sq <- as.numeric(effectiveSize(mcmc(sigma_sq_draws)))

  beta_ci          <- apply(beta_draws, 2L, quantile, probs = c(0.025, 0.975))
  covered_beta     <- (beta_ci[1L, ] <= true_beta) & (true_beta <= beta_ci[2L, ])
  sigma_sq_ci      <- quantile(sigma_sq_draws, probs = c(0.025, 0.975))
  covered_sigma_sq <- sigma_sq_ci[1L] <= true_sigma_sq &&
                      true_sigma_sq <= sigma_sq_ci[2L]

  diagnostics      <- fit$sampler_diagnostics()
  n_divergent      <- sum(diagnostics[, , "divergent__"])
  acceptance_rate  <- mean(diagnostics[, , "accept_stat__"])
  n_max_treedepth  <- sum(diagnostics[, , "treedepth__"] >= max_treedepth)
  diagnostic_summary <- tryCatch(
    fit$diagnostic_summary(quiet = TRUE),
    error = function(e) NULL
  )
  ebfmi <- if (is.null(diagnostic_summary)) NA_real_ else diagnostic_summary$ebfmi

  cat(sprintf(
    paste0(
      "    Chain seed=%d | cov_beta=(%.0f,%.0f,%.0f) ",
      "cov_sigma_sq=%.0f | ESS_b0=%.0f ESS_sigma_sq=%.0f | ",
      "divs=%d maxTD=%d | %.1fs\n"
    ),
    seed,
    covered_beta[1L] * 100,
    covered_beta[2L] * 100,
    covered_beta[3L] * 100,
    covered_sigma_sq * 100,
    ess_beta[1L],
    ess_sigma_sq,
    n_divergent,
    n_max_treedepth,
    runtime
  ))

  list(
    parameterization  = "noncentered",
    beta_draws        = beta_draws,
    sigma_sq_draws    = sigma_sq_draws,
    beta_mean         = colMeans(beta_draws),
    sigma_sq_mean     = mean(sigma_sq_draws),
    covered_beta      = covered_beta,
    covered_sigma_sq  = covered_sigma_sq,
    ess_beta          = ess_beta,
    ess_sigma_sq      = ess_sigma_sq,
    n_divergent       = n_divergent,
    n_max_treedepth   = n_max_treedepth,
    acceptance_rate   = acceptance_rate,
    ebfmi             = ebfmi,
    runtime           = runtime,
    true_beta         = true_beta,
    true_sigma_sq     = true_sigma_sq,
    calibration       = "analytic_gaussian_balle_wang_2018",
    sensitivity       = sensitivity,
    delta             = delta,
    sigma_dp          = sigma_dp,
    s_true            = s_true,
    sdp               = sdp
  )
}

# =============================================================================
# Run all independently generated replicates for one experimental grid cell.
# =============================================================================
run_study <- function(epsilon, n, C, true_sigma_sq, stan_model, n_chains) {
  base_seed <- cell_base_seed(epsilon, n, true_sigma_sq)
  seeds     <- base_seed + seq_len(n_chains)

  dir.create("results_analytic_gaussian", showWarnings = FALSE, recursive = TRUE)

  ckpt_fname <- sprintf(
    paste0(
      "results_analytic_gaussian/hmc_linreg_hierarch_noncentered_eps%.1f_n%d_C%.1f_",
      "sigma_sq%g_ckpt.rdata"
    ),
    epsilon, n, C, true_sigma_sq
  )

  results     <- vector("list", n_chains)
  start_chain <- 1L

  if (file.exists(ckpt_fname)) {
    load(ckpt_fname)  # loads ckpt_data
    if (!identical(ckpt_data$calibration, "analytic_gaussian_balle_wang_2018")) {
      stop("Checkpoint uses a different privacy calibration: ", ckpt_fname)
    }

    if (!identical(ckpt_data$parameterization, "noncentered")) {
      stop("Checkpoint exists but is not from the non-centered driver: ", ckpt_fname)
    }

    if (ckpt_data$n_completed < n_chains) {
      results <- c(
        ckpt_data$results,
        vector("list", n_chains - ckpt_data$n_completed)
      )
      start_chain <- ckpt_data$n_completed + 1L
      cat(sprintf(
        "  Resuming from checkpoint: %d/%d chains already done.\n",
        ckpt_data$n_completed, n_chains
      ))
    } else {
      cat("  Checkpoint shows all chains completed; proceeding to save results.\n")
      results <- ckpt_data$results[seq_len(n_chains)]
      start_chain <- n_chains + 1L
    }
  }

  pending_chains <- if (start_chain <= n_chains) seq.int(start_chain, n_chains) else integer(0)
  for (chain in pending_chains) {
    cat(sprintf("  Chain %d/%d (seed=%d)\n", chain, n_chains, seeds[chain]))

    results[chain] <- list(run_single_rep(
      epsilon      = epsilon,
      n            = n,
      C            = C,
      true_sigma_sq = true_sigma_sq,
      seed          = seeds[chain],
      stan_model    = stan_model
    ))

    ckpt_data <- list(
      calibration      = "analytic_gaussian_balle_wang_2018",
      parameterization = "noncentered",
      epsilon          = epsilon,
      n                = n,
      C                = C,
      true_sigma_sq    = true_sigma_sq,
      n_chains         = n_chains,
      n_completed      = chain,
      seeds            = seeds,
      results          = results[seq_len(chain)]
    )

    save(ckpt_data, file = ckpt_fname)
    cat(sprintf(
      "  Checkpoint saved (%d/%d chains) -> %s\n",
      chain, n_chains, ckpt_fname
    ))
  }

  valid   <- !vapply(results, is.null, logical(1))
  n_valid <- sum(valid)

  if (n_valid == 0L) {
    cat("\n=== NON-CENTERED SUMMARY ACROSS 0 CHAINS (all failed) ===\n")
    return(invisible(NULL))
  }

  vr <- results[valid]

  cov_beta     <- colMeans(do.call(rbind, lapply(vr, `[[`, "covered_beta")))
  cov_sigma_sq <- mean(vapply(vr, `[[`, logical(1), "covered_sigma_sq"))

  ess_beta_mat     <- do.call(rbind, lapply(vr, `[[`, "ess_beta"))
  ess_beta_avg     <- colMeans(ess_beta_mat)
  ess_sigma_sq_avg <- mean(vapply(vr, `[[`, numeric(1), "ess_sigma_sq"))
  runtime_avg      <- mean(vapply(vr, `[[`, numeric(1), "runtime"))
  divs_total       <- sum(vapply(vr, `[[`, numeric(1), "n_divergent"))
  max_td_total     <- sum(vapply(vr, `[[`, numeric(1), "n_max_treedepth"))
  accept_avg       <- mean(vapply(vr, `[[`, numeric(1), "acceptance_rate"))

  ess_per_sec_beta     <- ess_beta_avg / runtime_avg
  ess_per_sec_sigma_sq <- ess_sigma_sq_avg / runtime_avg

  cat(sprintf("\n=== NON-CENTERED SUMMARY ACROSS %d CHAINS ===\n", n_valid))
  cat(sprintf("Coverage beta0:          %.2f\n", cov_beta[1L]))
  cat(sprintf("Coverage beta1:          %.2f\n", cov_beta[2L]))
  cat(sprintf("Coverage beta2:          %.2f\n", cov_beta[3L]))
  cat(sprintf("Coverage sigma_sq:       %.2f\n", cov_sigma_sq))
  cat(sprintf("ESS beta0:               %.0f\n", ess_beta_avg[1L]))
  cat(sprintf("ESS beta1:               %.0f\n", ess_beta_avg[2L]))
  cat(sprintf("ESS beta2:               %.0f\n", ess_beta_avg[3L]))
  cat(sprintf("ESS sigma_sq:            %.0f\n", ess_sigma_sq_avg))
  cat(sprintf("ESS beta0/sec:           %.2f\n", ess_per_sec_beta[1L]))
  cat(sprintf("ESS beta1/sec:           %.2f\n", ess_per_sec_beta[2L]))
  cat(sprintf("ESS beta2/sec:           %.2f\n", ess_per_sec_beta[3L]))
  cat(sprintf("ESS sigma_sq/sec:        %.2f\n", ess_per_sec_sigma_sq))
  cat(sprintf("Mean runtime (s):        %.1f\n", runtime_avg))
  cat(sprintf("Mean accept rate:        %.3f\n", accept_avg))
  cat(sprintf("Total divergences:       %d\n", divs_total))
  cat(sprintf("Total max-treedepth:     %d\n", max_td_total))

  fname <- sprintf(
    paste0(
      "results_analytic_gaussian/hmc_linreg_hierarch_noncentered_eps%.1f_n%d_C%.1f_",
      "sigma_sq%g.rdata"
    ),
    epsilon, n, C, true_sigma_sq
  )

  results_summary <- list(
    calibration           = "analytic_gaussian_balle_wang_2018",
    parameterization      = "noncentered",
    epsilon               = epsilon,
    n                     = n,
    C                     = C,
    true_sigma_sq         = true_sigma_sq,
    n_chains              = n_chains,
    n_valid               = n_valid,
    seeds                 = seeds,
    cov_beta              = cov_beta,
    cov_sigma_sq          = cov_sigma_sq,
    ess_beta              = ess_beta_avg,
    ess_sigma_sq          = ess_sigma_sq_avg,
    ess_per_sec_beta      = ess_per_sec_beta,
    ess_per_sec_sigma_sq  = ess_per_sec_sigma_sq,
    runtime               = runtime_avg,
    accept_rate           = accept_avg,
    divergences           = divs_total,
    max_treedepth         = max_td_total,
    results               = results
  )

  save(results_summary, file = fname)
  cat(sprintf("Saved: %s\n", fname))
}

# =============================================================================
# Main
# =============================================================================
stan_file <- "linreg_private_hierarch_noncentered.stan"
if (!file.exists(stan_file)) {
  stop("Stan file not found in the working directory: ", stan_file)
}

stan_mod <- cmdstan_model(stan_file)

cat(sprintf(
  paste0(
    "Running NON-CENTERED model: epsilon=%.4f n=%d C=%.4f ",
    "true_sigma_sq=%.4f n_chains=%d\n"
  ),
  epsilon_arg, n_arg, C_arg, true_sigma_sq_arg, n_chains
))

run_study(
  epsilon       = epsilon_arg,
  n             = n_arg,
  C             = C_arg,
  true_sigma_sq = true_sigma_sq_arg,
  stan_model    = stan_mod,
  n_chains      = n_chains
)

cat("Job completed at:", format(Sys.time()), "\n")