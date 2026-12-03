# =============================================================================
# Gibbs sampler for DP Bayesian linear regression -- full hierarchical model.
#
# Same model and privacy mechanism as private_hmc_linreg_stan_hierarch.r /
# linreg_private_hierarch.stan, but using a Gibbs sampler with MH-within-Gibbs
# for the latent (x0_i, y_lat_i).
#
# Model:
#   x_i | mu, Phi         ~ N_p(mu, Phi^{-1})
#   y_i | x_i, beta, tau  ~ N((1, x_i)' beta, sigma_sq)  sigma_sq = 1/tau
#
# Priors (paper, p=2):
#   beta | tau ~ N_{p+1}(m_beta, tau^{-1} V^{-1})    (precision = tau * V)
#   tau        ~ Gamma(a_tau/2, b_tau/2)              (shape, rate)
#   mu         ~ N_p(theta_mu, Sigma_mu)
#   Phi        ~ Wishart_p(nu_phi, W_phi)
#
# Privacy (Gaussian mechanism):
#   sdp ~ N(s(x_clamped, y_clamped), sigma_dp^2 I_d),  d = (p+1) + 1 + p(p+3)/2
#
# Usage: Rscript private_gibbs_linreg_hiearch.r <epsilon> <n> <C> <true_sigma_sq> [n_chains]
# =============================================================================

library(MASS)
library(coda)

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
if (length(args) < 4)
  stop("Usage: Rscript private_gibbs_linreg_hiearch.r <epsilon> <n> <C> <true_sigma_sq> [n_chains]")

epsilon_arg       <- as.numeric(args[1])
n_arg             <- as.integer(args[2])
C_arg             <- as.numeric(args[3])
true_sigma_sq_arg <- as.numeric(args[4])
n_chains          <- if (length(args) >= 5) as.integer(args[5]) else 10L

# =============================================================================
# Deterministic per-cell seed (same formula as private_hmc_linreg_stan_hierarch.r
# so both samplers use identical privatized datasets per replicate)
# =============================================================================
cell_base_seed <- function(epsilon, n, true_sigma_sq) {
  eps_vals      <- c(0.1, 0.3, 1.0, 3.0, 10.0)
  n_vals        <- c(100L, 200L, 500L, 1000L, 2000L)
  sigma_sq_vals <- c(10.0, 1.0, 0.1, 0.01)

  eps_idx      <- match(round(epsilon,       4), round(eps_vals,      4))
  n_idx        <- match(as.integer(n),           n_vals)
  sigma_sq_idx <- match(round(true_sigma_sq, 6), round(sigma_sq_vals, 6))

  if (anyNA(c(eps_idx, n_idx, sigma_sq_idx)))
    stop(sprintf("Unknown grid cell: eps=%g  n=%d  sigma_sq=%g",
                 epsilon, n, true_sigma_sq))

  idx <- (eps_idx - 1L) * 20L + (n_idx - 1L) * 4L + (sigma_sq_idx - 1L)
  30000L + idx * 100L
}

# =============================================================================
# Sufficient statistics (layout matches linreg_private_hierarch.stan):
#   s[1:(p+1)]  = X_tilde' y_tilde
#   s[p+2]      = y_tilde' y_tilde
#   s[(p+3):d]  = upper tri of X_tilde'X_tilde, excluding (1,1)
# where x_tilde_i = (1, clamp(x0_i,C)/C),  y_tilde_i = clamp(y_lat_i,C)/C.
# =============================================================================
compute_s_i <- function(x0_i, y_lat_i, C, p) {
  d <- (p + 1) + 1 + p * (p + 3) / 2
  x0_tilde <- pmax(-1, pmin(1, x0_i / C))
  y_tilde  <- max(-1, min(1, y_lat_i / C))
  x_tilde  <- c(1, x0_tilde)
  s <- numeric(d)
  s[1:(p + 1)] <- x_tilde * y_tilde
  s[p + 2]     <- y_tilde^2
  idx <- p + 3
  for (r in 1:(p + 1)) {
    for (cc in r:(p + 1)) {
      if (r == 1 && cc == 1) next
      s[idx] <- x_tilde[r] * x_tilde[cc]
      idx <- idx + 1
    }
  }
  s
}

compute_s <- function(x0, y_lat, C, p) {
  n <- nrow(x0)
  d <- (p + 1) + 1 + p * (p + 3) / 2
  s <- numeric(d)
  for (i in seq_len(n)) {
    s <- s + compute_s_i(x0[i, ], y_lat[i], C, p)
  }
  s
}

# =============================================================================
# Gibbs full-conditional updates
# =============================================================================

update_beta <- function(state, m_beta, V) {
  X            <- cbind(1, state$x0)
  XtX          <- crossprod(X)
  Xty          <- crossprod(X, state$y_lat)
  prec_factor  <- V + XtX
  pf_inv       <- chol2inv(chol(prec_factor))
  post_cov     <- pf_inv / state$tau
  post_mean    <- as.vector(pf_inv %*% (V %*% m_beta + Xty))
  state$beta   <- as.vector(MASS::mvrnorm(1, mu = post_mean, Sigma = post_cov))
  state
}

update_tau <- function(state, m_beta, V, a_tau, b_tau, n, p) {
  X        <- cbind(1, state$x0)
  resid    <- state$y_lat - as.vector(X %*% state$beta)
  RSS      <- sum(resid^2)
  beta_dev <- state$beta - m_beta
  prior_q  <- as.numeric(crossprod(beta_dev, V %*% beta_dev))
  shape    <- (a_tau + n + p + 1) / 2
  rate     <- (b_tau + RSS + prior_q) / 2
  state$tau <- rgamma(1, shape = shape, rate = rate)
  state
}

update_mu <- function(state, theta_mu, Sigma_mu_inv, n) {
  prec     <- Sigma_mu_inv + n * state$Phi
  post_cov <- chol2inv(chol(prec))
  x_sum    <- colSums(state$x0)
  post_mean <- as.vector(post_cov %*%
                         (Sigma_mu_inv %*% theta_mu + state$Phi %*% x_sum))
  state$mu  <- as.vector(MASS::mvrnorm(1, mu = post_mean, Sigma = post_cov))
  state
}

update_Phi <- function(state, nu_phi, W_phi_inv, n) {
  centered  <- sweep(state$x0, 2, state$mu, "-")
  S         <- crossprod(centered)
  scale     <- chol2inv(chol(W_phi_inv + S))
  state$Phi <- rWishart(1, df = nu_phi + n, Sigma = scale)[, , 1]
  state
}

update_xi_yi <- function(state, sdp, sigma_dp, C, p, L_Phi_inv, sigma_y) {
  n   <- nrow(state$x0)
  acc <- 0L
  for (i in seq_len(n)) {
    x0_new <- as.vector(state$mu + L_Phi_inv %*% rnorm(p))
    x_new  <- c(1, x0_new)
    y_new  <- sum(x_new * state$beta) + rnorm(1, 0, sigma_y)

    s_old_i <- compute_s_i(state$x0[i, ], state$y_lat[i], C, p)
    s_new_i <- compute_s_i(x0_new,        y_new,         C, p)
    s_prop  <- state$s - s_old_i + s_new_i

    log_alpha <- (sum((sdp - state$s)^2) - sum((sdp - s_prop)^2)) /
                 (2 * sigma_dp^2)

    if (log(runif(1)) < log_alpha) {
      state$x0[i, ]  <- x0_new
      state$y_lat[i] <- y_new
      state$s        <- s_prop
      acc            <- acc + 1L
    }
  }
  state$acc <- acc / n
  state
}

# =============================================================================
# run_single_rep
# =============================================================================
run_single_rep <- function(epsilon, n, C, true_sigma_sq, seed,
                           iter_warmup   = 1000L,
                           iter_sampling = 5000L) {
  set.seed(seed)

  true_tau  <- 1 / true_sigma_sq

  p         <- 2L
  true_beta <- c(0, -1, 1)
  true_mu   <- c(-1, 1)
  true_Phi  <- diag(p)

  m_beta   <- rep(0, p + 1)
  V        <- diag(p + 1)
  a_tau    <- 2; b_tau <- 2
  theta_mu <- rep(0, p)
  Sigma_mu <- diag(p)
  nu_phi   <- 2
  W_phi    <- diag(p)

  Sigma_mu_inv <- chol2inv(chol(Sigma_mu))
  W_phi_inv    <- chol2inv(chol(W_phi))

  # Fixed-size replace-one adjacency. Each normalized record contributes
  # coordinates in [-1,1], giving a conservative joint L2 bound.
  # These statistics are SUMS, so sensitivity is not divided by n.
  # Privacy calibration
  d_stat      <- (p + 1L) + 1L + p * (p + 3L) / 2L   # = 9
  sensitivity <- 2 * sqrt(d_stat)
  delta       <- 1 / n^2
  sigma_dp    <- analytic_gaussian_sigma(epsilon, delta, sensitivity)

  # Generate data
  L_true_cov_x <- t(chol(solve(true_Phi)))
  x0_true      <- t(true_mu + L_true_cov_x %*% matrix(rnorm(n * p), p, n))
  x_true       <- cbind(1, x0_true)
  y_true       <- rnorm(n, as.vector(x_true %*% true_beta), 1 / sqrt(true_tau))

  # Compute and privatize sufficient statistics
  clamp_fn <- function(x, C) pmax(-C, pmin(C, x))
  x0_tilde <- matrix(clamp_fn(x0_true, C) / C, n, p)
  y_tilde  <- clamp_fn(y_true, C) / C
  x_tilde  <- cbind(1, x0_tilde)

  s_Xty <- colSums(x_tilde * y_tilde)
  s_yty <- sum(y_tilde^2)
  XtX   <- crossprod(x_tilde)
  s_XtX <- c()
  for (r in seq_len(p + 1L)) {
    for (cc in r:(p + 1L)) {
      if (r == 1L && cc == 1L) next
      s_XtX <- c(s_XtX, XtX[r, cc])
    }
  }
  s_true <- c(s_Xty, s_yty, s_XtX)
  sdp    <- s_true + rnorm(d_stat, 0, sigma_dp)

  # Initialise
  state <- list(
    beta  = rep(0, p + 1),
    tau   = 1.0,
    mu    = rep(0, p),
    Phi   = diag(p),
    x0    = matrix(runif(n * p, -0.5 * C, 0.5 * C), n, p),
    y_lat = runif(n, -0.5 * C, 0.5 * C)
  )
  state$s <- compute_s(state$x0, state$y_lat, C, p)

  # Storage
  total_iter <- iter_warmup + iter_sampling
  beta_chain <- matrix(NA_real_, nrow = total_iter, ncol = p + 1)
  tau_chain  <- numeric(total_iter)
  acc_chain  <- numeric(total_iter)

  # Gibbs sweep
  t_global_total <- 0
  t_latent_total <- 0
  tstart <- proc.time()[["elapsed"]]
  for (it in seq_len(total_iter)) {
    t0 <- proc.time()[["elapsed"]]
    state <- update_beta(state, m_beta, V)
    state <- update_tau(state, m_beta, V, a_tau, b_tau, n, p)
    state <- update_mu(state, theta_mu, Sigma_mu_inv, n)
    state <- update_Phi(state, nu_phi, W_phi_inv, n)
    Phi_inv   <- chol2inv(chol(state$Phi))
    L_Phi_inv <- t(chol(Phi_inv))
    sigma_y   <- 1 / sqrt(state$tau)
    t_global_total <- t_global_total + proc.time()[["elapsed"]] - t0

    t1 <- proc.time()[["elapsed"]]
    state <- update_xi_yi(state, sdp, sigma_dp, C, p, L_Phi_inv, sigma_y)
    t_latent_total <- t_latent_total + proc.time()[["elapsed"]] - t1

    beta_chain[it, ] <- state$beta
    tau_chain[it]    <- state$tau
    acc_chain[it]    <- state$acc
  }
  runtime <- proc.time()[["elapsed"]] - tstart
  global_ms_per_sweep <- (t_global_total / total_iter) * 1000
  latent_ms_per_sweep <- (t_latent_total / total_iter) * 1000

  # Drop warmup
  keep             <- (iter_warmup + 1L):total_iter
  beta_draws       <- beta_chain[keep, , drop = FALSE]
  sigma_sq_draws   <- 1 / tau_chain[keep]

  ess_beta     <- as.numeric(effectiveSize(mcmc(beta_draws)))
  ess_sigma_sq <- as.numeric(effectiveSize(mcmc(sigma_sq_draws)))

  # Coverage
  beta_ci         <- apply(beta_draws, 2, quantile, c(0.025, 0.975))
  covered_beta    <- (beta_ci[1, ] <= true_beta) & (true_beta <= beta_ci[2, ])
  sigma_sq_ci     <- quantile(sigma_sq_draws, c(0.025, 0.975))
  covered_sigma_sq <- (sigma_sq_ci[1] <= true_sigma_sq) & (true_sigma_sq <= sigma_sq_ci[2])

  cat(sprintf(
    "    Chain seed=%d | cov_beta=(%.0f,%.0f,%.0f) cov_sigma_sq=%.0f | ESS_b0=%.0f ESS_sigma_sq=%.0f | acc=%.3f | %.1fs\n",
    seed,
    covered_beta[1]*100, covered_beta[2]*100, covered_beta[3]*100,
    covered_sigma_sq*100,
    ess_beta[1], ess_sigma_sq,
    mean(acc_chain[keep]), runtime
  ))
  cat(sprintf(
    "      global_updates=%.3fms/sweep  latent_updates=%.3fms/sweep  total=%.3fms/sweep\n",
    global_ms_per_sweep, latent_ms_per_sweep, global_ms_per_sweep + latent_ms_per_sweep
  ))

  list(
    beta_draws            = beta_draws,
    sigma_sq_draws        = sigma_sq_draws,
    beta_mean             = colMeans(beta_draws),
    sigma_sq_mean         = mean(sigma_sq_draws),
    covered_beta          = covered_beta,
    covered_sigma_sq      = covered_sigma_sq,
    ess_beta              = ess_beta,
    ess_sigma_sq          = ess_sigma_sq,
    accept_rate           = mean(acc_chain[keep]),
    runtime               = runtime,
    global_ms_per_sweep   = global_ms_per_sweep,
    latent_ms_per_sweep   = latent_ms_per_sweep,
    true_beta             = true_beta,
    true_sigma_sq         = true_sigma_sq,
    calibration           = "analytic_gaussian_balle_wang_2018",
    sensitivity           = sensitivity,
    delta                 = delta,
    sigma_dp              = sigma_dp
  )
}

# =============================================================================
# run_study
# =============================================================================
run_study <- function(epsilon, n, C, true_sigma_sq, n_chains, bench_mode = FALSE) {
  base_seed <- cell_base_seed(epsilon, n, true_sigma_sq)
  seeds     <- base_seed + seq_len(n_chains)

  dir.create("results_analytic_gaussian", showWarnings = FALSE)
  ckpt_fname <- sprintf(
    "results_analytic_gaussian/gibbs_linreg_hierarch_eps%.1f_n%d_C%.1f_sigma_sq%g_ckpt.rdata",
    epsilon, n, C, true_sigma_sq
  )

  results     <- vector("list", n_chains)
  start_chain <- 1L
  if (!bench_mode && file.exists(ckpt_fname)) {
    load(ckpt_fname)   # loads ckpt_data
    if (ckpt_data$n_completed < n_chains) {
      results     <- c(ckpt_data$results,
                       vector("list", n_chains - ckpt_data$n_completed))
      start_chain <- ckpt_data$n_completed + 1L
      cat(sprintf("  Resuming from checkpoint: %d/%d chains already done.\n",
                  ckpt_data$n_completed, n_chains))
    } else {
      cat("  Checkpoint shows all chains completed; nothing to do.\n")
      return(invisible(NULL))
    }
  }

  for (chain in seq(start_chain, n_chains)) {
    cat(sprintf("  Chain %d/%d (seed=%d)\n", chain, n_chains, seeds[chain]))
    results[[chain]] <- run_single_rep(epsilon, n, C, true_sigma_sq, seeds[chain])
    ckpt_data <- list(
      calibration   = "analytic_gaussian_balle_wang_2018",
      epsilon       = epsilon,
      n             = n,
      C             = C,
      true_sigma_sq = true_sigma_sq,
      n_chains      = n_chains,
      n_completed   = chain,
      seeds         = seeds,
      results       = results[seq_len(chain)]
    )
    save(ckpt_data, file = ckpt_fname)
    cat(sprintf("  Checkpoint saved (%d/%d chains) -> %s\n",
                chain, n_chains, ckpt_fname))
  }

  valid   <- !sapply(results, is.null)
  n_valid <- sum(valid)

  if (n_valid == 0) {
    cat("\n=== SUMMARY ACROSS 0 CHAINS (all failed) ===\n")
    return(invisible(NULL))
  }

  vr <- results[valid]

  cov_beta     <- colMeans(do.call(rbind, lapply(vr, `[[`, "covered_beta")))
  cov_sigma_sq <- mean(sapply(vr, `[[`, "covered_sigma_sq"))

  ess_beta_mat     <- do.call(rbind, lapply(vr, `[[`, "ess_beta"))
  ess_beta_avg     <- colMeans(ess_beta_mat)
  ess_sigma_sq_avg <- mean(sapply(vr, `[[`, "ess_sigma_sq"))
  runtime_avg      <- mean(sapply(vr, `[[`, "runtime"))
  accept_avg       <- mean(sapply(vr, `[[`, "accept_rate"))

  ess_per_sec_beta     <- ess_beta_avg / runtime_avg
  ess_per_sec_sigma_sq <- ess_sigma_sq_avg / runtime_avg

  cat(sprintf("\n=== SUMMARY ACROSS %d CHAINS ===\n", n_valid))
  cat(sprintf("Coverage beta0:          %.2f\n", cov_beta[1]))
  cat(sprintf("Coverage beta1:          %.2f\n", cov_beta[2]))
  cat(sprintf("Coverage beta2:          %.2f\n", cov_beta[3]))
  cat(sprintf("Coverage sigma_sq:       %.2f\n", cov_sigma_sq))
  cat(sprintf("ESS beta0:               %.0f\n", ess_beta_avg[1]))
  cat(sprintf("ESS beta1:               %.0f\n", ess_beta_avg[2]))
  cat(sprintf("ESS beta2:               %.0f\n", ess_beta_avg[3]))
  cat(sprintf("ESS sigma_sq:            %.0f\n", ess_sigma_sq_avg))
  cat(sprintf("ESS beta0/sec:           %.2f\n", ess_per_sec_beta[1]))
  cat(sprintf("ESS beta1/sec:           %.2f\n", ess_per_sec_beta[2]))
  cat(sprintf("ESS beta2/sec:           %.2f\n", ess_per_sec_beta[3]))
  cat(sprintf("ESS sigma_sq/sec:        %.2f\n", ess_per_sec_sigma_sq))
  cat(sprintf("Mean runtime (s):        %.1f\n", runtime_avg))
  cat(sprintf("Mean accept rate:        %.3f\n", accept_avg))

  dir.create("results_analytic_gaussian", showWarnings = FALSE)
  fname <- sprintf(
    "results_analytic_gaussian/%sgibbs_linreg_hierarch_eps%.1f_n%d_C%.1f_sigma_sq%g.rdata",
    if (bench_mode) "bench_" else "", epsilon, n, C, true_sigma_sq
  )
  results_summary <- list(
    calibration          = "analytic_gaussian_balle_wang_2018",
    epsilon              = epsilon,
    n                    = n,
    C                    = C,
    true_sigma_sq        = true_sigma_sq,
    n_chains             = n_chains,
    n_valid              = n_valid,
    seeds                = seeds,
    cov_beta             = cov_beta,
    cov_sigma_sq         = cov_sigma_sq,
    ess_beta             = ess_beta_avg,
    ess_sigma_sq         = ess_sigma_sq_avg,
    ess_per_sec_beta     = ess_per_sec_beta,
    ess_per_sec_sigma_sq = ess_per_sec_sigma_sq,
    runtime              = runtime_avg,
    accept_rate          = accept_avg,
    results              = results
  )
  save(results_summary, file = fname)
  cat(sprintf("Saved: %s\n", fname))
}

# =============================================================================
# Main
# =============================================================================
cat(sprintf(
  "Running: epsilon=%.4f  n=%d  C=%.4f  true_sigma_sq=%.4f  n_chains=%d\n",
  epsilon_arg, n_arg, C_arg, true_sigma_sq_arg, n_chains
))

bench_mode <- length(args) >= 6 && args[6] == "bench"
run_study(epsilon_arg, n_arg, C_arg, true_sigma_sq_arg, n_chains, bench_mode = bench_mode)

cat("Job completed at:", format(Sys.time()), "\n")
