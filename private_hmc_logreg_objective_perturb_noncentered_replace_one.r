# =============================================================================
# HMC full-data augmentation for objective-perturbed logistic regression
# with an intercept and an UNKNOWN Beta covariate distribution.
#
# This is the NON-CENTERED version corresponding to
#   logreg_objective_perturb_full_intercept_betaX_privateMomK9010_noncentered.stan
#
# Sampling coordinates:
#   beta = sqrt(s0_sq) * z_beta
#   log(kappa_x) = mu_log_kappa + sigma_log_kappa * z_kappa
#   logit(u_i) = mu_T + sigma_T * z_x_i, using the exact transformed
#     Beta density for z_x_i
#   y_cont_i = mu_i + sigma_yi * z_y_i
#
# Generative model (p = 1):
#   m_x ~ Beta(a_m, b_m)
#   log(kappa_x) ~ N(mu_log_kappa, sigma_log_kappa^2)
#   u_i | m_x,kappa_x ~ Beta(m_x*kappa_x, (1-m_x)*kappa_x)
#   x_i = 2*u_i - 1
#   beta ~ N(0, s0_sq I_2)
#   y_i | x_i,beta ~ Bernoulli_logit(beta[1] + beta[2] * x_i)
#
# Two private releases are passed to Stan:
#   1. beta_tilde, the objective-perturbed optimizer; and
#   2. moment_tilde, a K-norm release of (mean(u), mean(u^2)).
# Stan treats X and y as latent; y is represented with the same Gaussian
# relaxation as in the previous full-data augmentation implementation.
#
# Privacy-budget split under fixed-size replace-one adjacency:
#   epsilon_op  = 0.90 * epsilon
#   epsilon_mom = 0.10 * epsilon
# OP uses internal add/remove budgets epsilon_op/2 and
# delta/(1+exp(epsilon_op/2)); the K-norm moment release is unchanged.
#
# Usage:
#   Rscript private_hmc_logreg_noncentered_replace_one.R \
#     <s0_sq> <epsilon> <n> [n_reps]
#
# Fixed hyperparameters below can be edited if desired:
#   m_x ~ Beta(2,2)
#   log(kappa_x) ~ N(log(10), 1^2)
# =============================================================================

suppressPackageStartupMessages(library(cmdstanr))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop(paste(
    paste0(
      "Usage: Rscript ",
      "private_hmc_logreg_noncentered_replace_one.R"
    ),
    "<s0_sq> <epsilon> <n> [n_reps]"
  ))
}

s0_sq_arg   <- as.numeric(args[1L])
epsilon_arg <- as.numeric(args[2L])
n_arg       <- as.integer(args[3L])
n_reps      <- if (length(args) >= 4L) as.integer(args[4L]) else 10L

if (!is.finite(s0_sq_arg) || s0_sq_arg <= 0) stop("s0_sq must be > 0")
if (!is.finite(epsilon_arg) || epsilon_arg <= 0) stop("epsilon must be > 0")
if (is.na(n_arg) || n_arg < 2L) stop("n must be >= 2 so delta = 1/n^2 is in (0,1)")
if (is.na(n_reps) || n_reps < 1L) stop("n_reps must be >= 1")

# This experiment is deliberately p=1 so x in [-1,1] and
# ||(1,x)||_2 <= sqrt(2), exactly matching the previous privacy bound.
p_arg <- 1L
q_arg <- 2L
n_chains <- 4L

# Hyperparameters for the covariate population distribution.
a_m <- 2.0
b_m <- 2.0
mu_log_kappa <- log(10.0)
sigma_log_kappa <- 1.0

# Privacy-budget split used in the optimal-debiased experiment.
op_budget_fraction <- 0.90
moment_budget_fraction <- 0.10

if (abs(op_budget_fraction + moment_budget_fraction - 1.0) > 1e-12)
  stop("Privacy-budget fractions must sum to one")

# Fixed-size replace-one calibration using the add/remove OP theorem.
# A replacement is two add/remove steps: (a,b) -> (2a,(1+exp(a))*b).
# n is a PUBLIC calibration size; all parameters remain fixed along that path.
# Logistic loss: gradient norm <= R, Hessian eigenvalue <= R^2/4.
# The theorem concerns the exact minimizer. BFGS below is a numerical
# approximation, and its residual is not a formal numerical DP certificate.
calibrate_logistic_op <- function(epsilon, n, R_design = sqrt(2)) {
  if (length(epsilon) != 1L || !is.finite(epsilon) || epsilon <= 0)
    stop("epsilon must be a finite positive scalar")
  if (length(n) != 1L || !is.finite(n) || n < 2 || n != floor(n))
    stop("n must be a public integer >= 2")
  if (length(R_design) != 1L || !is.finite(R_design) || R_design <= 0)
    stop("R_design must be a finite positive scalar")

  epsilon_op <- op_budget_fraction * epsilon
  epsilon_mom <- moment_budget_fraction * epsilon
  delta <- 1 / n^2
  epsilon_ar <- epsilon_op / 2
  # Stable log(delta / (1 + exp(epsilon_ar))).
  log_delta_ar <- log(delta) - epsilon_ar - log1p(exp(-epsilon_ar))
  delta_ar <- exp(log_delta_ar)
  gamma <- R_design^2 / (2 * epsilon_ar)
  sigma_V <- R_design *
    sqrt(8 * (log(2) - log_delta_ar) + 4 * epsilon_ar) / epsilon_ar
  if (!all(is.finite(c(gamma, sigma_V, log_delta_ar))) ||
      gamma <= 0 || sigma_V <= 0 || delta <= 0)
    stop("Calibration is outside the supported numerical range")

  list(adjacency = "replace_one", calibration = "op_add_remove_to_replace_one_v1",
       n_public = n, R_design = R_design,
       epsilon_op = epsilon_op, epsilon_mom = epsilon_mom, delta = delta,
       epsilon_ar = epsilon_ar, delta_ar = delta_ar,
       log_delta_ar = log_delta_ar, gamma = gamma, sigma_V = sigma_V)
}

cell_base_seed <- function(s0_sq, epsilon, n) {
  s0_vals  <- c(0.1, 0.5, 1.0, 2.0, 5.0)
  eps_vals <- c(0.1, 0.3, 1.0, 3.0, 10.0)
  n_vals   <- c(100L, 200L, 500L, 1000L, 2000L)

  s0_idx  <- match(round(s0_sq, 4L), round(s0_vals, 4L))
  eps_idx <- match(round(epsilon, 4L), round(eps_vals, 4L))
  n_idx   <- match(as.integer(n), n_vals)

  if (anyNA(c(s0_idx, eps_idx, n_idx))) {
    raw <- paste(round(s0_sq, 6L), round(epsilon, 6L), n, sep = "_")
    return(as.integer((sum(utf8ToInt(raw)) * 1031L + nchar(raw) * 97L) %%
                        90000000L + 1000000L))
  }

  idx <- (s0_idx - 1L) * (length(eps_vals) * length(n_vals)) +
    (eps_idx - 1L) * length(n_vals) + (n_idx - 1L)
  180000L + idx * 100L
}

stable_sigmoid <- function(x) {
  ifelse(x >= 0, 1 / (1 + exp(-x)), exp(x) / (1 + exp(x)))
}

stable_log1p_exp <- function(x) {
  ifelse(x > 0, x + log1p(exp(-x)), log1p(exp(x)))
}

augment_design <- function(x) cbind(1, x)

# -----------------------------------------------------------------------------
# K-norm mechanism for (mean(u), mean(u^2)), where u is in [0,1].
# -----------------------------------------------------------------------------

k_lower <- function(x) {
  if (x <= -0.5) return((x + 1.0)^2 - 1.0)
  if (x < 0.5) return(x - 0.25)
  x^2
}

k_upper <- function(x) {
  if (x <= -0.5) return(-x^2)
  if (x < 0.5) return(x + 0.25)
  -(x - 1.0)^2 + 1.0
}

# Draw N_K with density proportional to exp(-||N_K||_K). In dimension two,
# the radial distribution is Gamma(d+1,1) = Gamma(3,1).
draw_k_norm_moment_noise <- function() {
  repeat {
    direction <- runif(2L, min = -1.0, max = 1.0)

    if (direction[2L] >= k_lower(direction[1L]) &&
        direction[2L] <= k_upper(direction[1L])) {
      break
    }
  }

  rgamma(1L, shape = 3.0, rate = 1.0) * direction
}

release_beta_moments <- function(u, epsilon_mom) {
  if (length(u) < 1L || any(!is.finite(u)) || any(u < 0 | u > 1))
    stop("u must be a nonempty finite vector in [0,1]")
  if (!is.finite(epsilon_mom) || epsilon_mom <= 0)
    stop("epsilon_mom must be > 0")

  n <- length(u)
  truth <- c(mean_u = mean(u), mean_u2 = mean(u^2))
  noise <- draw_k_norm_moment_noise()
  release <- truth + noise / (epsilon_mom * n)

  list(release = release, truth = truth, noise = noise)
}

logistic_gradient <- function(theta, Z, y, gamma, V) {
  mu <- stable_sigmoid(as.vector(Z %*% theta))
  as.vector(crossprod(Z, mu - y)) + gamma * theta + V
}

solve_objective_perturbation <- function(Z, y, gamma, V) {
  q <- ncol(Z)

  obj <- function(theta) {
    eta <- as.vector(Z %*% theta)
    sum(stable_log1p_exp(eta)) - sum(y * eta) +
      gamma / 2 * sum(theta^2) + sum(V * theta)
  }

  grad <- function(theta) logistic_gradient(theta, Z, y, gamma, V)

  ans <- optim(
    par = rep(0, q), fn = obj, gr = grad, method = "BFGS",
    control = list(maxit = 2000L, reltol = 1e-14)
  )

  if (ans$convergence != 0L)
    warning(sprintf("optim convergence code %d", ans$convergence))

  ans$par
}

summarize_scalar <- function(draws, truth) {
  ci <- as.numeric(quantile(draws, probs = c(0.025, 0.975)))
  list(
    mean = mean(draws),
    sd = sd(draws),
    ci = ci,
    covered = ci[1L] <= truth && truth <= ci[2L]
  )
}

summarize_stan_fit <- function(fit, true_beta, beta_tilde,
                               m_x_true, kappa_x_true) {
  beta_draws <- fit$draws("beta", format = "matrix")
  mean_beta <- colMeans(beta_draws)
  sd_beta <- apply(beta_draws, 2L, sd)
  ci_beta <- apply(beta_draws, 2L, quantile, probs = c(0.025, 0.975))
  covered_beta <- ci_beta[1L, ] <= true_beta & true_beta <= ci_beta[2L, ]

  m_draws <- as.numeric(fit$draws("m_x", format = "matrix"))
  kappa_draws <- as.numeric(fit$draws("kappa_x", format = "matrix"))
  m_summ <- summarize_scalar(m_draws, m_x_true)
  kappa_summ <- summarize_scalar(kappa_draws, kappa_x_true)

  if (requireNamespace("posterior", quietly = TRUE)) {
    ds <- posterior::summarize_draws(
      fit$draws(c("beta", "m_x", "kappa_x")),
      c("ess_bulk", "ess_tail", "rhat")
    )

    # Expected row order is beta[1], beta[2], m_x, kappa_x.
    ess_bulk_beta <- ds$ess_bulk[match(c("beta[1]", "beta[2]"), ds$variable)]
    ess_tail_beta <- ds$ess_tail[match(c("beta[1]", "beta[2]"), ds$variable)]
    rhat_beta <- ds$rhat[match(c("beta[1]", "beta[2]"), ds$variable)]

    idx_m <- match("m_x", ds$variable)
    idx_k <- match("kappa_x", ds$variable)
    ess_m <- ds$ess_bulk[idx_m]
    rhat_m <- ds$rhat[idx_m]
    ess_k <- ds$ess_bulk[idx_k]
    rhat_k <- ds$rhat[idx_k]
  } else {
    if (!requireNamespace("coda", quietly = TRUE))
      stop("Install posterior or coda")

    ess_bulk_beta <- as.numeric(coda::effectiveSize(beta_draws))
    ess_tail_beta <- rep(NA_real_, length(true_beta))
    rhat_beta <- rep(NA_real_, length(true_beta))
    ess_m <- as.numeric(coda::effectiveSize(m_draws))
    ess_k <- as.numeric(coda::effectiveSize(kappa_draws))
    rhat_m <- NA_real_
    rhat_k <- NA_real_
  }

  diag <- fit$sampler_diagnostics()

  list(
    beta_mean = mean_beta,
    beta_sd = sd_beta,
    beta_ci = ci_beta,
    beta_covered = covered_beta,
    pmse = mean((mean_beta - true_beta)^2),
    tilde_se = mean((beta_tilde - true_beta)^2),
    beta_ess_bulk = ess_bulk_beta,
    beta_ess_tail = ess_tail_beta,
    beta_rhat = rhat_beta,

    m_x = m_summ,
    m_x_ess_bulk = ess_m,
    m_x_rhat = rhat_m,
    kappa_x = kappa_summ,
    kappa_x_ess_bulk = ess_k,
    kappa_x_rhat = rhat_k,

    n_divergent = sum(diag[, , "divergent__"])
  )
}

run_single_rep <- function(s0_sq, epsilon, n, stan_model, seed,
                           iter_warmup = 1000L,
                           iter_sampling = 5000L,
                           adapt_delta = 0.90,
                           max_treedepth = 12L) {
  set.seed(seed)
  p <- p_arg
  q <- q_arg

  # For z_i=(1,x_i) and x_i in [-1,1], ||z_i||_2 <= sqrt(2).
  privacy <- calibrate_logistic_op(epsilon, n)
  R_design <- privacy$R_design
  epsilon_op <- privacy$epsilon_op
  epsilon_mom <- privacy$epsilon_mom
  delta <- privacy$delta
  gamma <- privacy$gamma
  sigma_V <- privacy$sigma_V

  cat(sprintf(
    paste0(
      "  epsilon_total=%.4g epsilon_op=%.4g epsilon_mom=%.4g ",
      "R=%.4g gamma=%.4g delta=%.4g sigma_V=%.4g\n"
    ),
    epsilon, epsilon_op, epsilon_mom,
    R_design, gamma, delta, sigma_V
  ))

  # ---------------------------------------------------------------------------
  # Draw one complete data-generating model from the hierarchical prior.
  # ---------------------------------------------------------------------------
  beta_true <- rnorm(q, 0, sqrt(s0_sq))
  names(beta_true) <- c("beta0", "beta1")

  m_x_true <- rbeta(1L, a_m, b_m)
  log_kappa_x_true <- rnorm(1L, mu_log_kappa, sigma_log_kappa)
  kappa_x_true <- exp(log_kappa_x_true)
  alpha_x_true <- m_x_true * kappa_x_true
  beta_shape_x_true <- (1 - m_x_true) * kappa_x_true

  u_true <- rbeta(n, alpha_x_true, beta_shape_x_true)
  x_true <- 2 * u_true - 1
  Z_true <- augment_design(x_true)

  prob_true <- stable_sigmoid(as.vector(Z_true %*% beta_true))
  y_bin <- rbinom(n, 1L, prob_true)

  # Objective perturbation release.
  V <- rnorm(q, 0, sigma_V)
  beta_tilde <- solve_objective_perturbation(Z_true, y_bin, gamma, V)
  names(beta_tilde) <- names(beta_true)

  foc_resid <- max(abs(logistic_gradient(
    beta_tilde, Z_true, y_bin, gamma, V
  )))

  # K-norm release of the first two moments of the Beta variable u. This is
  # the same moment mechanism used in the optimal-debiased experiment.
  private_moments <- release_beta_moments(
    u = u_true,
    epsilon_mom = epsilon_mom
  )
  moment_tilde <- private_moments$release
  moment_true <- private_moments$truth
  moment_noise <- private_moments$noise

  cat("  beta_true:    ", paste(round(beta_true, 3), collapse = ", "), "\n")
  cat("  beta_tilde:   ", paste(round(beta_tilde, 3), collapse = ", "), "\n")
  cat("  V:            ", paste(round(V, 3), collapse = ", "), "\n")
  cat(sprintf("  m_x_true:      %.4f\n", m_x_true))
  cat(sprintf("  kappa_x_true:  %.4f\n", kappa_x_true))
  cat(sprintf("  X true range:  [%.4f, %.4f]\n", min(x_true), max(x_true)))
  cat(sprintf(
    "  true moments:    E[u]=%.4f E[u^2]=%.4f\n",
    moment_true[1L], moment_true[2L]
  ))
  cat(sprintf(
    "  private moments: E[u]=%.4f E[u^2]=%.4f\n",
    moment_tilde[1L], moment_tilde[2L]
  ))
  cat("  K-noise:       ", paste(round(moment_noise, 4L), collapse = ", "), "\n")

  stan_data <- list(
    n = n,
    p = p,
    q = q,
    beta_tilde = as.vector(beta_tilde),
    moment_tilde = as.vector(moment_tilde),
    epsilon_mom = epsilon_mom,
    s0_sq = s0_sq,
    gamma = gamma,
    sigma_V = sigma_V,
    a_m = a_m,
    b_m = b_m,
    mu_log_kappa = mu_log_kappa,
    sigma_log_kappa = sigma_log_kappa
  )

  # Non-centered initialization drawn from the hierarchical prior.
  # z_x is computed from a Beta draw so that its initial value follows the
  # exact standardized logit-Beta distribution used by the Stan target.
  make_init <- function() {
    m0 <- min(max(rbeta(1L, a_m, b_m), 0.02), 0.98)
    z_k0 <- rnorm(1L)
    log_k0 <- mu_log_kappa + sigma_log_kappa * z_k0
    kappa0 <- exp(log_k0)
    alpha0 <- m0 * kappa0
    beta_shape0 <- (1 - m0) * kappa0

    u0 <- rbeta(n, alpha0, beta_shape0)
    u0 <- pmin(pmax(u0, 1e-10), 1 - 1e-10)
    mu_T0 <- digamma(alpha0) - digamma(beta_shape0)
    sigma_T0 <- sqrt(trigamma(alpha0) + trigamma(beta_shape0))
    z_x0 <- (qlogis(u0) - mu_T0) / sigma_T0

    list(
      z_beta = rnorm(q),
      m_x = m0,
      z_kappa = z_k0,
      z_x = z_x0,
      z_y = rnorm(n)
    )
  }

  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    stan_model$sample(
      data = stan_data,
      init = make_init,
      chains = n_chains,
      parallel_chains = n_chains,
      iter_warmup = iter_warmup,
      iter_sampling = iter_sampling,
      adapt_delta = adapt_delta,
      max_treedepth = max_treedepth,
      refresh = 200L,
      seed = seed
    ),
    error = function(e) {
      message("  Stan error: ", conditionMessage(e))
      NULL
    }
  )
  runtime <- proc.time()[["elapsed"]] - t0

  if (is.null(fit)) return(NULL)

  # All diagnostics and posterior summaries are outside the timed region.
  print(fit$cmdstan_diagnose())
  print(fit$summary(c(
    "beta", "m_x", "kappa_x", "x_pop_mean", "x_pop_sd",
    "log_op_lik", "log_moment_lik", "moment_gauge",
    "log_det_H", "log_y_lik", "log_x_lik",
    "log_zx_density", "log_zy_density"
  )))
  cat("y_cont range:", range(fit$draws("y_cont", format = "matrix")), "\n")
  cat("x latent range:", range(fit$draws("x", format = "matrix")), "\n")

  summ <- summarize_stan_fit(
    fit, beta_true, beta_tilde, m_x_true, kappa_x_true
  )

  cat(sprintf(
    paste0(
      "    seed=%d | beta cov=(%s) | beta ESS=(%s) | ",
      "m cov=%s ESS=%.0f | kappa cov=%s ESS=%.0f | divs=%d | %.1fs\n"
    ),
    seed,
    paste(sprintf("%.0f%%", 100 * summ$beta_covered), collapse = ","),
    paste(sprintf("%.0f", summ$beta_ess_bulk), collapse = ","),
    ifelse(summ$m_x$covered, "yes", "no"), summ$m_x_ess_bulk,
    ifelse(summ$kappa_x$covered, "yes", "no"), summ$kappa_x_ess_bulk,
    summ$n_divergent,
    runtime
  ))

  list(
    seed = seed,
    epsilon = epsilon,
    epsilon_op = epsilon_op,
    epsilon_mom = epsilon_mom,
    delta = delta,
    privacy_calibration = privacy,
    beta_true = beta_true,
    beta_tilde = beta_tilde,
    V_true = V,
    foc_resid = foc_resid,

    moment_true = moment_true,
    moment_tilde = moment_tilde,
    moment_noise = moment_noise,
    moment_mse = mean((moment_tilde - moment_true)^2),

    m_x_true = m_x_true,
    log_kappa_x_true = log_kappa_x_true,
    kappa_x_true = kappa_x_true,
    alpha_x_true = alpha_x_true,
    beta_shape_x_true = beta_shape_x_true,
    u_true = u_true,
    x_true = x_true,
    y_true = y_bin,

    beta_draws = fit$draws("beta", format = "matrix"),
    m_x_draws = fit$draws("m_x", format = "matrix"),
    kappa_x_draws = fit$draws("kappa_x", format = "matrix"),

    summ = summ,
    runtime = runtime,
    R_design = R_design,
    gamma = gamma,
    sigma_V = sigma_V
  )
}

run_study <- function(s0_sq, epsilon, n, stan_model, n_reps) {
  p <- p_arg
  q <- q_arg
  privacy <- calibrate_logistic_op(epsilon, n)
  R_design <- privacy$R_design
  epsilon_op <- privacy$epsilon_op
  epsilon_mom <- privacy$epsilon_mom
  delta <- privacy$delta
  gamma <- privacy$gamma
  sigma_V <- privacy$sigma_V

  base_seed <- cell_base_seed(s0_sq, epsilon, n)
  seeds <- base_seed + seq_len(n_reps)

  dir.create("results_replace_one", showWarnings = FALSE)
  fstem <- sprintf(
    paste0(
      "results_replace_one/hmc_logreg_objperturb_full_intercept_betaX_",
      "privateMomK9010_noncentered_",
      "s0sq%.2f_eps%.2f_n%d_p%d_q%d"
    ),
    s0_sq, epsilon, n, p, q
  )
  ckpt <- sprintf("%s_rep%d_ckpt.rdata", fstem, seq_len(n_reps))

  cat(paste0(
    "=== Non-centered HMC objective perturbation + private Beta moments: ",
    "intercept + hierarchical Beta X ===\n"
  ))
  cat(sprintf(
    paste0(
      "  s0_sq=%.4g epsilon_total=%.4g epsilon_op=%.4g ",
      "epsilon_mom=%.4g delta=%.4g gamma=%.4g sigma_V=%.4g ",
      "n=%d p=%d q=%d reps=%d\n",
      "  m_x ~ Beta(%.3g, %.3g), log(kappa_x) ~ N(%.3g, %.3g^2)\n"
    ),
    s0_sq, epsilon, epsilon_op, epsilon_mom, delta, gamma, sigma_V,
    n, p, q, n_reps,
    a_m, b_m, mu_log_kappa, sigma_log_kappa
  ))

  results <- vector("list", n_reps)
  todo <- integer()

  for (k in seq_len(n_reps)) {
    if (file.exists(ckpt[k])) {
      e <- new.env(parent = emptyenv())
      load(ckpt[k], envir = e)
      cached <- e$rep_result
      if (!is.null(cached) &&
          isTRUE(all.equal(cached$privacy_calibration, privacy)) &&
          identical(cached$seed, seeds[k])) {
        results[k] <- list(cached)
        cat(sprintf("  Rep %d loaded from checkpoint\n", k))
      } else {
        todo <- c(todo, k)
        cat(sprintf("  Rep %d checkpoint incompatible or failed; rerunning\n", k))
      }
    } else {
      todo <- c(todo, k)
    }
  }

  for (k in todo) {
    cat(sprintf("  Rep %d/%d seed=%d\n", k, n_reps, seeds[k]))

    res <- tryCatch(
      run_single_rep(s0_sq, epsilon, n, stan_model, seeds[k]),
      error = function(e) {
        message("  Rep error: ", conditionMessage(e))
        NULL
      }
    )

    rep_result <- res
    if (!is.null(res)) save(rep_result, file = ckpt[k])  # failed reps are not checkpointed, so they rerun on resume
    results[k] <- list(res)
  }

  valid <- !sapply(results, is.null)
  vr <- results[valid]
  n_valid <- length(vr)

  cat(sprintf("\n=== SUMMARY (%d/%d succeeded) ===\n", n_valid, n_reps))

  if (n_valid == 0L) {
    saveRDS(list(results = results, privacy_calibration = privacy), paste0(fstem, ".rds"))
    return(invisible(NULL))
  }

  beta_cov_mat <- do.call(rbind, lapply(vr, function(r) r$summ$beta_covered))
  beta_ess_mat <- do.call(rbind, lapply(vr, function(r) r$summ$beta_ess_bulk))
  beta_rhat_mat <- do.call(rbind, lapply(vr, function(r) r$summ$beta_rhat))

  m_cov <- sapply(vr, function(r) r$summ$m_x$covered)
  m_ess <- sapply(vr, function(r) r$summ$m_x_ess_bulk)
  m_rhat <- sapply(vr, function(r) r$summ$m_x_rhat)

  k_cov <- sapply(vr, function(r) r$summ$kappa_x$covered)
  k_ess <- sapply(vr, function(r) r$summ$kappa_x_ess_bulk)
  k_rhat <- sapply(vr, function(r) r$summ$kappa_x_rhat)

  rt <- sapply(vr, `[[`, "runtime")
  pmse <- sapply(vr, function(r) r$summ$pmse)
  tilde_se <- sapply(vr, function(r) r$summ$tilde_se)
  moment_mse <- sapply(vr, `[[`, "moment_mse")
  divs <- sapply(vr, function(r) r$summ$n_divergent)

  beta_cov_mean <- colMeans(beta_cov_mat)
  beta_ess_mean <- colMeans(beta_ess_mat)
  beta_rhat_max <- apply(beta_rhat_mat, 2L, max, na.rm = TRUE)
  coef_names <- c("beta0", "beta1")

  for (j in seq_len(q))
    cat(sprintf("  Coverage %s: %.2f\n", coef_names[j], beta_cov_mean[j]))
  for (j in seq_len(q))
    cat(sprintf("  ESS %s: %.0f\n", coef_names[j], beta_ess_mean[j]))

  cat(sprintf("  Coverage m_x: %.2f\n", mean(m_cov)))
  cat(sprintf("  ESS m_x: %.0f\n", mean(m_ess, na.rm = TRUE)))
  cat(sprintf("  Coverage kappa_x: %.2f\n", mean(k_cov)))
  cat(sprintf("  ESS kappa_x: %.0f\n", mean(k_ess, na.rm = TRUE)))
  cat(sprintf("  PMSE avg: %.4f\n", mean(pmse)))
  cat(sprintf("  beta_tilde SE avg: %.4f\n", mean(tilde_se)))
  cat(sprintf("  private moment MSE avg: %.6f\n", mean(moment_mse)))
  cat(sprintf("  Runtime avg: %.1fs\n", mean(rt)))
  cat(sprintf("  Total divergences: %d\n", sum(divs)))

  all_cols <- c(
    "rep", "seed", "status", "epsilon_total", "epsilon_op",
    "epsilon_mom", "delta", "runtime", "foc_resid", "n_divergent",
    "pmse", "tilde_se", "moment_mse",
    "mean_u_true", "mean_u_private", "mean_u2_true", "mean_u2_private",
    "moment_noise_1", "moment_noise_2",
    unlist(lapply(coef_names, function(nm)
      paste0(nm, c(
        "_true", "_tilde", "_mean", "_sd", "_ci_lo", "_ci_hi",
        "_covered", "_ess_bulk", "_rhat"
      )))),
    "m_x_true", "m_x_mean", "m_x_sd", "m_x_ci_lo", "m_x_ci_hi",
    "m_x_covered", "m_x_ess_bulk", "m_x_rhat",
    "kappa_x_true", "kappa_x_mean", "kappa_x_sd",
    "kappa_x_ci_lo", "kappa_x_ci_hi", "kappa_x_covered",
    "kappa_x_ess_bulk", "kappa_x_rhat"
  )

  rows <- lapply(seq_len(n_reps), function(k) {
    r <- results[[k]]

    if (is.null(r)) {
      row <- as.data.frame(matrix(NA_real_, nrow = 1L, ncol = length(all_cols)))
      colnames(row) <- all_cols
      row$rep <- k
      row$seed <- seeds[k]
      row$status <- "failed"
      return(row)
    }

    s <- r$summ
    row <- data.frame(
      rep = k,
      seed = r$seed,
      status = "ok",
      epsilon_total = r$epsilon,
      epsilon_op = r$epsilon_op,
      epsilon_mom = r$epsilon_mom,
      delta = r$delta,
      runtime = r$runtime,
      foc_resid = r$foc_resid,
      n_divergent = s$n_divergent,
      pmse = s$pmse,
      tilde_se = s$tilde_se,
      moment_mse = r$moment_mse,
      mean_u_true = r$moment_true[1L],
      mean_u_private = r$moment_tilde[1L],
      mean_u2_true = r$moment_true[2L],
      mean_u2_private = r$moment_tilde[2L],
      moment_noise_1 = r$moment_noise[1L],
      moment_noise_2 = r$moment_noise[2L]
    )

    for (j in seq_len(q)) {
      nm <- coef_names[j]
      row[[paste0(nm, "_true")]] <- r$beta_true[j]
      row[[paste0(nm, "_tilde")]] <- r$beta_tilde[j]
      row[[paste0(nm, "_mean")]] <- s$beta_mean[j]
      row[[paste0(nm, "_sd")]] <- s$beta_sd[j]
      row[[paste0(nm, "_ci_lo")]] <- s$beta_ci[1L, j]
      row[[paste0(nm, "_ci_hi")]] <- s$beta_ci[2L, j]
      row[[paste0(nm, "_covered")]] <- as.integer(s$beta_covered[j])
      row[[paste0(nm, "_ess_bulk")]] <- s$beta_ess_bulk[j]
      row[[paste0(nm, "_rhat")]] <- s$beta_rhat[j]
    }

    row$m_x_true <- r$m_x_true
    row$m_x_mean <- s$m_x$mean
    row$m_x_sd <- s$m_x$sd
    row$m_x_ci_lo <- s$m_x$ci[1L]
    row$m_x_ci_hi <- s$m_x$ci[2L]
    row$m_x_covered <- as.integer(s$m_x$covered)
    row$m_x_ess_bulk <- s$m_x_ess_bulk
    row$m_x_rhat <- s$m_x_rhat

    row$kappa_x_true <- r$kappa_x_true
    row$kappa_x_mean <- s$kappa_x$mean
    row$kappa_x_sd <- s$kappa_x$sd
    row$kappa_x_ci_lo <- s$kappa_x$ci[1L]
    row$kappa_x_ci_hi <- s$kappa_x$ci[2L]
    row$kappa_x_covered <- as.integer(s$kappa_x$covered)
    row$kappa_x_ess_bulk <- s$kappa_x_ess_bulk
    row$kappa_x_rhat <- s$kappa_x_rhat

    row
  })

  write.csv(
    do.call(rbind, rows),
    paste0(fstem, "_summary.csv"),
    row.names = FALSE
  )

  result_summary <- list(
    s0_sq = s0_sq,
    epsilon = epsilon,
    epsilon_op = epsilon_op,
    epsilon_mom = epsilon_mom,
    op_budget_fraction = op_budget_fraction,
    moment_budget_fraction = moment_budget_fraction,
    delta = delta,
    privacy_calibration = privacy,
    n = n,
    p = p,
    q = q,
    parameterization = "noncentered",
    R_design = R_design,
    gamma = gamma,
    sigma_V = sigma_V,
    a_m = a_m,
    b_m = b_m,
    mu_log_kappa = mu_log_kappa,
    sigma_log_kappa = sigma_log_kappa,
    method = paste0(
      "objective_perturbation_plus_Knorm_moments_",
      "full_augmentation_intercept_betaX_noncentered"
    ),
    n_reps = n_reps,
    n_valid = n_valid,
    seeds = seeds,
    beta_cov_mean = beta_cov_mean,
    beta_ess_mean = beta_ess_mean,
    beta_rhat_max = beta_rhat_max,
    m_x_coverage = mean(m_cov),
    m_x_ess_mean = mean(m_ess, na.rm = TRUE),
    m_x_rhat_max = if (all(is.na(m_rhat))) NA_real_ else max(m_rhat, na.rm = TRUE),
    kappa_x_coverage = mean(k_cov),
    kappa_x_ess_mean = mean(k_ess, na.rm = TRUE),
    kappa_x_rhat_max = if (all(is.na(k_rhat))) NA_real_ else max(k_rhat, na.rm = TRUE),
    pmse_avg = mean(pmse),
    tilde_se_avg = mean(tilde_se),
    moment_mse_avg = mean(moment_mse),
    runtime_avg = mean(rt),
    divergences = sum(divs),
    results = results
  )

  saveRDS(result_summary, paste0(fstem, ".rds"))
  for (f in ckpt) if (file.exists(f)) file.remove(f)

  cat(sprintf("Saved: %s.rds\n", fstem))
  cat(sprintf("Saved: %s_summary.csv\n", fstem))

  invisible(result_summary)
}

stan_mod <- cmdstan_model(
  "logreg_objective_perturb_full_intercept_betaX_privateMomK9010_noncentered.stan"
)

cat(sprintf(
  "Running: s0_sq=%.4g epsilon=%.4g n=%d p=%d q=%d reps=%d\n",
  s0_sq_arg, epsilon_arg, n_arg, p_arg, q_arg, n_reps
))

run_study(s0_sq_arg, epsilon_arg, n_arg, stan_mod, n_reps)
cat("Job completed at:", format(Sys.time()), "\n")