#!/usr/bin/env Rscript

# =============================================================================
# private_gibbs_logreg_replace_one.R
#
# Gibbs / MH-within-Gibbs sampler for Bayesian logistic regression under:
#   1. an objective-perturbed logistic-regression release beta_tilde; and
#   2. a K-norm release of the first two moments of the Beta covariate u.
#
# Generative model (p = 1):
#   m_x ~ Beta(a_m, b_m)
#   log(kappa_x) ~ N(mu_log_kappa, sigma_log_kappa^2)
#   u_i | m_x,kappa_x ~ Beta(m_x*kappa_x, (1-m_x)*kappa_x)
#   x_i = 2*u_i - 1
#   beta = (beta0,beta1)' ~ N_2(0, s0_sq I_2)
#   y_i | x_i,beta ~ Bernoulli_logit(beta0 + beta1*x_i)
#
# Observed private releases:
#   beta_tilde: objective-perturbed logistic-regression optimizer
#   moment_tilde:
#       (mean(u), mean(u^2)) + N_K / (epsilon_mom*n),
#       with density p(N_K) proportional to exp(-||N_K||_K)
#
# Privacy-budget split under fixed-size replace-one adjacency:
#   epsilon_op  = 0.90 * epsilon
#   epsilon_mom = 0.10 * epsilon
#
# OP uses internal add/remove budgets epsilon_op/2 and
# delta/(1+exp(epsilon_op/2)); the moment calibration is unchanged.
# For the ideal exact optimizer, the OP release is (epsilon_op, delta)-DP and the
# K-norm moment release is (epsilon_mom, 0)-DP. Sequential composition gives
# the combined release (epsilon, delta)-DP.
#
# Posterior target:
#   p(beta,m_x,log(kappa_x),u,y | beta_tilde,moment_tilde)
#     proportional to
#       p(beta) p(m_x) p(log(kappa_x))
#       prod_i p(u_i | m_x,kappa_x) p(y_i | u_i,beta)
#       p(beta_tilde | u,y) p(moment_tilde | u).
#
# Exact-y Gibbs / MH-within-Gibbs updates:
#   1. Jointly update each (u_i,y_i) from its conditional generative model.
#      Those model/proposal terms cancel, leaving the objective-perturbation
#      likelihood and private-moment likelihood in the MH ratio.
#   2. Update beta with random-walk MH from p(beta | u,y).
#   3. Update m_x on eta_m = logit(m_x) with random-walk MH.
#   4. Update log(kappa_x) with random-walk MH.
#
# Usage:
#   Rscript private_gibbs_logreg_replace_one.R \
#     <s0_sq> <epsilon> <n> [n_reps] [n_beta_proposals] \
#     [step_beta] [step_m] [step_log_kappa]
#
# Defaults:
#   n_reps = 10
#   n_beta_proposals = 3
#   step_beta = 0.10
#   step_m = 0.15
#   step_log_kappa = 0.10
# =============================================================================

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 3L) {
  stop(paste(
    "Usage: Rscript private_gibbs_logreg_replace_one.R",
    "<s0_sq> <epsilon> <n> [n_reps] [n_beta_proposals]",
    "[step_beta] [step_m] [step_log_kappa]"
  ))
}

s0_sq_arg         <- as.numeric(args[1L])
epsilon_arg       <- as.numeric(args[2L])
n_arg             <- as.integer(args[3L])
n_reps            <- if (length(args) >= 4L) as.integer(args[4L]) else 10L
n_beta_proposals   <- if (length(args) >= 5L) as.integer(args[5L]) else 3L
step_beta_arg      <- if (length(args) >= 6L) as.numeric(args[6L]) else 0.10
step_m_arg         <- if (length(args) >= 7L) as.numeric(args[7L]) else 0.15
step_log_kappa_arg <- if (length(args) >= 8L) as.numeric(args[8L]) else 0.10

if (!is.finite(s0_sq_arg) || s0_sq_arg <= 0)
  stop("s0_sq must be > 0")
if (!is.finite(epsilon_arg) || epsilon_arg <= 0)
  stop("epsilon must be > 0")
if (is.na(n_arg) || n_arg < 2L)
  stop("n must be >= 2 so delta = 1/n^2 is in (0,1)")
if (is.na(n_reps) || n_reps < 1L)
  stop("n_reps must be >= 1")
if (is.na(n_beta_proposals) || n_beta_proposals < 1L)
  stop("n_beta_proposals must be >= 1")
if (!is.finite(step_beta_arg) || step_beta_arg <= 0)
  stop("step_beta must be > 0")
if (!is.finite(step_m_arg) || step_m_arg <= 0)
  stop("step_m must be > 0")
if (!is.finite(step_log_kappa_arg) || step_log_kappa_arg <= 0)
  stop("step_log_kappa must be > 0")

suppressPackageStartupMessages(library(coda))

p_arg <- 1L
q_arg <- 2L

# Hyperparameters for the unknown Beta covariate population.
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

# =============================================================================
# Deterministic seeds
# =============================================================================

cell_base_seed <- function(s0_sq, epsilon, n) {
  s0_vals  <- c(0.1, 0.5, 1.0, 2.0, 5.0)
  eps_vals <- c(0.1, 0.3, 1.0, 3.0, 10.0)
  n_vals   <- c(100L, 200L, 500L, 1000L, 2000L)

  s0_idx  <- match(round(s0_sq, 4L), round(s0_vals, 4L))
  eps_idx <- match(round(epsilon, 4L), round(eps_vals, 4L))
  n_idx   <- match(as.integer(n), n_vals)

  if (anyNA(c(s0_idx, eps_idx, n_idx))) {
    raw <- paste(round(s0_sq, 6L), round(epsilon, 6L), n, sep = "_")
    return(as.integer(
      (sum(utf8ToInt(raw)) * 1031L + nchar(raw) * 97L) %%
        90000000L + 1000000L
    ))
  }

  idx <- (s0_idx - 1L) * (length(eps_vals) * length(n_vals)) +
    (eps_idx - 1L) * length(n_vals) + (n_idx - 1L)

  180000L + idx * 100L
}

# =============================================================================
# Numerical and model helpers
# =============================================================================

stable_sigmoid <- function(x) {
  ifelse(
    x >= 0,
    1.0 / (1.0 + exp(-x)),
    exp(x) / (1.0 + exp(x))
  )
}

stable_log1p_exp <- function(x) {
  ifelse(x > 0, x + log1p(exp(-x)), log1p(exp(x)))
}

augment_design <- function(x) {
  cbind(`(Intercept)` = 1.0, x = as.numeric(x))
}

safe_logdet_spd <- function(A) {
  R <- tryCatch(chol(A), error = function(e) NULL)
  if (is.null(R)) return(-Inf)
  2.0 * sum(log(diag(R)))
}

draw_beta_open <- function(n, shape1, shape2) {
  if (!is.finite(shape1) || !is.finite(shape2) ||
      shape1 <= 0 || shape2 <= 0) {
    stop("Beta shapes must be finite and > 0")
  }

  out <- rbeta(n, shape1, shape2)
  bad <- !is.finite(out) | out <= 0 | out >= 1
  n_try <- 0L

  while (any(bad)) {
    out[bad] <- rbeta(sum(bad), shape1, shape2)
    bad <- !is.finite(out) | out <= 0 | out >= 1
    n_try <- n_try + 1L

    if (n_try > 100L)
      stop("Unable to draw interior Beta values")
  }

  out
}

# =============================================================================
# K-norm mechanism for (mean(u), mean(u^2)), u in [0,1]
# =============================================================================

# Lower and upper boundaries of the two-dimensional sensitivity body.
k_lower <- function(x) {
  if (x <= -0.5) return((x + 1.0)^2 - 1.0)
  if (x <   0.5) return(x - 0.25)
  x^2
}

k_upper <- function(x) {
  if (x <= -0.5) return(-x^2)
  if (x <   0.5) return(x + 0.25)
  -(x - 1.0)^2 + 1.0
}

# Exact sampler used in the optimal-debiased experiment:
# sample uniformly from the K-ball and multiply by Gamma(d+1,1), d=2.
draw_k_norm_moment_noise <- function() {
  repeat {
    direction <- runif(2L, min = -1.0, max = 1.0)

    if (direction[2L] >= k_lower(direction[1L]) &&
        direction[2L] <= k_upper(direction[1L])) {
      break
    }
  }

  radius <- rgamma(1L, shape = 3.0, rate = 1.0)
  radius * direction
}

# Minkowski functional of the same K-ball. If N_K has density proportional
# to exp(-||N_K||_K), this function returns ||N_K||_K.
k_norm_moment_gauge <- function(v) {
  if (length(v) != 2L || any(!is.finite(v)))
    return(Inf)

  a <- as.numeric(v[1L])
  b <- as.numeric(v[2L])

  # The sensitivity body is centrally symmetric.
  if (a < 0.0) {
    a <- -a
    b <- -b
  }

  if (a <= .Machine$double.eps)
    return(4.0 * abs(b))

  if (b >= 0.5 * a && b <= 1.5 * a) {
    return(max(
      a,
      a^2 / b,
      a^2 / (2.0 * a - b)
    ))
  }

  max(
    2.0 * a,
    4.0 * abs(b - a)
  )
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

  list(
    release = release,
    truth = truth,
    noise = noise
  )
}

# =============================================================================
# Objective perturbation
# =============================================================================

logistic_gradient <- function(theta, Z, y, gamma, V) {
  eta <- as.vector(Z %*% theta)
  mu <- stable_sigmoid(eta)
  as.vector(crossprod(Z, mu - y)) + gamma * theta + V
}

solve_objective_perturbation <- function(Z, y, gamma, V) {
  q <- ncol(Z)

  obj_fn <- function(theta) {
    eta <- as.vector(Z %*% theta)

    sum(stable_log1p_exp(eta)) -
      sum(y * eta) +
      (gamma / 2.0) * sum(theta^2) +
      sum(V * theta)
  }

  grad_fn <- function(theta) {
    logistic_gradient(theta, Z, y, gamma, V)
  }

  result <- tryCatch(
    optim(
      par = rep(0.0, q),
      fn = obj_fn,
      gr = grad_fn,
      method = "BFGS",
      control = list(maxit = 2000L, reltol = 1e-14)
    ),
    error = function(e) {
      message("  optim() error: ", conditionMessage(e))
      NULL
    }
  )

  if (is.null(result))
    stop("solve_objective_perturbation: optim() threw an error")

  if (result$convergence != 0L) {
    warning(sprintf(
      "solve_objective_perturbation: convergence=%d; message='%s'",
      result$convergence,
      ifelse(is.null(result$message), "", result$message)
    ))
  }

  result$par
}

# =============================================================================
# Hierarchical Beta-X targets
# =============================================================================

log_u_population <- function(u, m_x, log_kappa_x) {
  if (!is.finite(m_x) || m_x <= 0 || m_x >= 1 ||
      !is.finite(log_kappa_x)) {
    return(-Inf)
  }

  kappa_x <- exp(log_kappa_x)

  if (!is.finite(kappa_x) || kappa_x <= 0)
    return(-Inf)

  alpha_x <- m_x * kappa_x
  beta_shape_x <- (1.0 - m_x) * kappa_x

  if (!is.finite(alpha_x) || !is.finite(beta_shape_x) ||
      alpha_x <= 0 || beta_shape_x <= 0) {
    return(-Inf)
  }

  vals <- dbeta(u, shape1 = alpha_x, shape2 = beta_shape_x, log = TRUE)

  if (any(!is.finite(vals)))
    return(-Inf)

  sum(vals)
}

log_target_eta_m <- function(eta_m, u, log_kappa_x, a_m, b_m) {
  if (!is.finite(eta_m))
    return(-Inf)

  m_x <- plogis(eta_m)

  if (!is.finite(m_x) || m_x <= 0 || m_x >= 1)
    return(-Inf)

  log_u <- log_u_population(u, m_x, log_kappa_x)

  if (!is.finite(log_u))
    return(-Inf)

  log_prior_m <- dbeta(m_x, shape1 = a_m, shape2 = b_m, log = TRUE)

  # Jacobian for m_x = logistic(eta_m).
  log_jac <- -stable_log1p_exp(-eta_m) - stable_log1p_exp(eta_m)

  log_prior_m + log_u + log_jac
}

log_target_log_kappa <- function(log_kappa_x, u, m_x,
                                 mu_log_kappa, sigma_log_kappa) {
  if (!is.finite(log_kappa_x))
    return(-Inf)

  log_u <- log_u_population(u, m_x, log_kappa_x)

  if (!is.finite(log_u))
    return(-Inf)

  dnorm(
    log_kappa_x,
    mean = mu_log_kappa,
    sd = sigma_log_kappa,
    log = TRUE
  ) + log_u
}

# =============================================================================
# Gibbs / MH-within-Gibbs sampler
# =============================================================================

gibbs_sampler <- function(beta_tilde,
                          moment_tilde,
                          epsilon_mom,
                          gamma,
                          sigma_V,
                          s0_sq,
                          n,
                          a_m,
                          b_m,
                          mu_log_kappa,
                          sigma_log_kappa,
                          n_iter,
                          burnin,
                          thin,
                          step_beta,
                          step_m,
                          step_log_kappa,
                          beta_init,
                          m_x_init,
                          log_kappa_x_init,
                          u_init,
                          y_init,
                          n_beta_proposals = 3L) {

  q <- 2L

  if (length(beta_tilde) != q)
    stop("beta_tilde must have length 2")
  if (length(moment_tilde) != 2L || any(!is.finite(moment_tilde)))
    stop("moment_tilde must be a finite vector of length 2")
  if (!is.finite(epsilon_mom) || epsilon_mom <= 0)
    stop("epsilon_mom must be > 0")
  if (length(beta_init) != q)
    stop("beta_init must have length 2")
  if (length(u_init) != n)
    stop("u_init must have length n")
  if (length(y_init) != n)
    stop("y_init must have length n")
  if (any(u_init <= 0 | u_init >= 1))
    stop("all u_init values must lie in (0,1)")
  if (any(!y_init %in% c(0L, 1L)))
    stop("all y_init values must be binary")
  if (!is.finite(m_x_init) || m_x_init <= 0 || m_x_init >= 1)
    stop("m_x_init must lie in (0,1)")
  if (!is.finite(log_kappa_x_init))
    stop("log_kappa_x_init must be finite")
  if (burnin >= n_iter)
    stop("burnin must be less than n_iter")
  if (thin < 1L)
    stop("thin must be >= 1")

  beta_current <- as.vector(beta_init)
  m_x_current <- as.numeric(m_x_init)
  eta_m_current <- qlogis(m_x_current)
  log_kappa_current <- as.numeric(log_kappa_x_init)
  kappa_current <- exp(log_kappa_current)
  u_current <- as.numeric(u_init)
  x_current <- 2.0 * u_current - 1.0
  y_current <- as.integer(y_init)
  Z_current <- augment_design(x_current)

  beta_draws <- matrix(NA_real_, nrow = n_iter, ncol = q)
  colnames(beta_draws) <- c("beta0", "beta1")
  m_x_draws <- numeric(n_iter)
  log_kappa_draws <- numeric(n_iter)
  kappa_draws <- numeric(n_iter)

  acc_beta_sweeps <- 0L
  acc_beta_props <- 0L
  acc_uy <- 0L
  acc_m <- 0L
  acc_log_kappa <- 0L

  gamma_I <- gamma * diag(q)

  # Objective-perturbation sufficient quantities at beta_tilde.
  eta_tilde <- as.vector(Z_current %*% beta_tilde)
  mu_tilde <- stable_sigmoid(eta_tilde)
  w_current <- mu_tilde * (1.0 - mu_tilde)

  T1_current <- as.vector(crossprod(Z_current, mu_tilde - y_current))
  T2_current <- crossprod(Z_current, Z_current * w_current)

  # Implied K-norm noise for the private moment release:
  #   N_K = epsilon_mom *
  #         {n*moment_tilde - (sum(u),sum(u^2))}.
  moment_resid_current <- epsilon_mom * (
    n * moment_tilde - c(sum(u_current), sum(u_current^2))
  )
  moment_gauge_current <- k_norm_moment_gauge(moment_resid_current)

  for (iter in seq_len(n_iter)) {

    # -------------------------------------------------------------------------
    # 1. Jointly update each latent (u_i,y_i).
    # -------------------------------------------------------------------------

    kappa_current <- exp(log_kappa_current)
    alpha_current <- m_x_current * kappa_current
    beta_shape_current <- (1.0 - m_x_current) * kappa_current

    for (i in seq_len(n)) {
      u_i_star <- draw_beta_open(
        1L,
        alpha_current,
        beta_shape_current
      )
      x_i_star <- 2.0 * u_i_star - 1.0
      z_i_star <- c(1.0, x_i_star)

      eta_y_star <- sum(z_i_star * beta_current)
      y_i_star <- rbinom(
        1L,
        size = 1L,
        prob = stable_sigmoid(eta_y_star)
      )

      z_i_current <- Z_current[i, ]

      eta_tilde_star <- sum(z_i_star * beta_tilde)
      mu_tilde_star <- stable_sigmoid(eta_tilde_star)
      w_star <- mu_tilde_star * (1.0 - mu_tilde_star)

      T1_i_current <-
        (mu_tilde[i] - y_current[i]) * z_i_current
      T1_i_star <-
        (mu_tilde_star - y_i_star) * z_i_star
      T1_star <- T1_current - T1_i_current + T1_i_star

      T2_i_current <- w_current[i] * tcrossprod(z_i_current)
      T2_i_star <- w_star * tcrossprod(z_i_star)
      T2_star <- T2_current - T2_i_current + T2_i_star

      old_resid <- T1_current + gamma * beta_tilde
      new_resid <- T1_star + gamma * beta_tilde

      old_logdet <- safe_logdet_spd(T2_current + gamma_I)
      new_logdet <- safe_logdet_spd(T2_star + gamma_I)

      # Update the implied K-norm noise in O(1) time.
      moment_resid_star <-
        moment_resid_current +
        epsilon_mom * c(
          u_current[i] - u_i_star,
          u_current[i]^2 - u_i_star^2
        )

      moment_gauge_star <-
        k_norm_moment_gauge(moment_resid_star)

      # OP Gaussian density + OP Jacobian + K-norm moment density.
      log_accept_ratio <-
        (sum(old_resid^2) - sum(new_resid^2)) /
          (2.0 * sigma_V^2) +
        new_logdet - old_logdet +
        moment_gauge_current - moment_gauge_star

      if (is.finite(log_accept_ratio) &&
          log(runif(1L)) < min(0.0, log_accept_ratio)) {
        u_current[i] <- u_i_star
        x_current[i] <- x_i_star
        Z_current[i, ] <- z_i_star
        y_current[i] <- y_i_star
        mu_tilde[i] <- mu_tilde_star
        w_current[i] <- w_star
        T1_current <- T1_star
        T2_current <- T2_star
        moment_resid_current <- moment_resid_star
        moment_gauge_current <- moment_gauge_star
        acc_uy <- acc_uy + 1L
      }
    }

    # -------------------------------------------------------------------------
    # 2. Update beta by random-walk MH.
    # -------------------------------------------------------------------------

    beta_sweep_accepted <- FALSE

    for (prop in seq_len(n_beta_proposals)) {
      beta_star <- rnorm(q, mean = beta_current, sd = step_beta)

      eta_star <- as.vector(Z_current %*% beta_star)
      eta_curr <- as.vector(Z_current %*% beta_current)

      logpost_star <-
        sum(y_current * eta_star - stable_log1p_exp(eta_star)) -
        0.5 * sum(beta_star^2) / s0_sq

      logpost_curr <-
        sum(y_current * eta_curr - stable_log1p_exp(eta_curr)) -
        0.5 * sum(beta_current^2) / s0_sq

      log_accept_ratio <- logpost_star - logpost_curr

      if (is.finite(log_accept_ratio) &&
          log(runif(1L)) < min(0.0, log_accept_ratio)) {
        beta_current <- beta_star
        beta_sweep_accepted <- TRUE
        acc_beta_props <- acc_beta_props + 1L
      }
    }

    if (beta_sweep_accepted)
      acc_beta_sweeps <- acc_beta_sweeps + 1L

    # -------------------------------------------------------------------------
    # 3. Update m_x through eta_m = logit(m_x).
    # -------------------------------------------------------------------------

    eta_m_star <- rnorm(1L, mean = eta_m_current, sd = step_m)

    logpost_m_curr <- log_target_eta_m(
      eta_m_current,
      u = u_current,
      log_kappa_x = log_kappa_current,
      a_m = a_m,
      b_m = b_m
    )

    logpost_m_star <- log_target_eta_m(
      eta_m_star,
      u = u_current,
      log_kappa_x = log_kappa_current,
      a_m = a_m,
      b_m = b_m
    )

    log_accept_ratio <- logpost_m_star - logpost_m_curr

    if (is.finite(log_accept_ratio) &&
        log(runif(1L)) < min(0.0, log_accept_ratio)) {
      eta_m_current <- eta_m_star
      m_x_current <- plogis(eta_m_current)
      acc_m <- acc_m + 1L
    }

    # -------------------------------------------------------------------------
    # 4. Update log(kappa_x) by random-walk MH.
    # -------------------------------------------------------------------------

    log_kappa_star <- rnorm(
      1L,
      mean = log_kappa_current,
      sd = step_log_kappa
    )

    logpost_k_curr <- log_target_log_kappa(
      log_kappa_current,
      u = u_current,
      m_x = m_x_current,
      mu_log_kappa = mu_log_kappa,
      sigma_log_kappa = sigma_log_kappa
    )

    logpost_k_star <- log_target_log_kappa(
      log_kappa_star,
      u = u_current,
      m_x = m_x_current,
      mu_log_kappa = mu_log_kappa,
      sigma_log_kappa = sigma_log_kappa
    )

    log_accept_ratio <- logpost_k_star - logpost_k_curr

    if (is.finite(log_accept_ratio) &&
        log(runif(1L)) < min(0.0, log_accept_ratio)) {
      log_kappa_current <- log_kappa_star
      acc_log_kappa <- acc_log_kappa + 1L
    }

    kappa_current <- exp(log_kappa_current)

    beta_draws[iter, ] <- beta_current
    m_x_draws[iter] <- m_x_current
    log_kappa_draws[iter] <- log_kappa_current
    kappa_draws[iter] <- kappa_current
  }

  keep <- seq.int(from = burnin + 1L, to = n_iter, by = thin)

  list(
    beta_draws_raw = beta_draws,
    m_x_draws_raw = m_x_draws,
    log_kappa_draws_raw = log_kappa_draws,
    kappa_draws_raw = kappa_draws,
    keep = keep,
    acc_beta_sweeps = acc_beta_sweeps,
    acc_beta_props = acc_beta_props,
    acc_uy = acc_uy,
    acc_m = acc_m,
    acc_log_kappa = acc_log_kappa,
    final_moment_resid = moment_resid_current,
    final_moment_gauge = moment_gauge_current,
    n_iter = n_iter,
    n_beta_proposals = n_beta_proposals,
    n = n
  )
}

# =============================================================================
# Single replication
# =============================================================================

run_single_rep <- function(s0_sq,
                           epsilon,
                           n,
                           seed,
                           n_iter = 10000L,
                           burnin = 5000L,
                           thin = 1L,
                           step_beta = 0.10,
                           step_m = 0.15,
                           step_log_kappa = 0.10,
                           n_beta_proposals = 3L) {

  set.seed(seed)

  q <- q_arg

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
      "R_design=%.4g gamma=%.4g delta=%.4g sigma_V=%.4g\n"
    ),
    epsilon,
    epsilon_op,
    epsilon_mom,
    R_design,
    gamma,
    delta,
    sigma_V
  ))

  # ---------------------------------------------------------------------------
  # 1. Generate a complete hierarchical data set.
  # ---------------------------------------------------------------------------

  beta_true <- rnorm(q, mean = 0, sd = sqrt(s0_sq))
  names(beta_true) <- c("beta0", "beta1")

  m_x_true <- rbeta(1L, a_m, b_m)
  log_kappa_x_true <- rnorm(1L, mu_log_kappa, sigma_log_kappa)
  kappa_x_true <- exp(log_kappa_x_true)
  alpha_x_true <- m_x_true * kappa_x_true
  beta_shape_x_true <- (1.0 - m_x_true) * kappa_x_true

  u_true <- draw_beta_open(n, alpha_x_true, beta_shape_x_true)
  x_true <- 2.0 * u_true - 1.0
  Z_true <- augment_design(x_true)

  eta_true <- as.vector(Z_true %*% beta_true)
  prob_true <- stable_sigmoid(eta_true)
  y_true <- rbinom(n, size = 1L, prob = prob_true)

  # ---------------------------------------------------------------------------
  # 2. Generate the objective-perturbation release using epsilon_op.
  # ---------------------------------------------------------------------------

  V <- rnorm(q, mean = 0, sd = sigma_V)

  beta_tilde <- solve_objective_perturbation(
    Z = Z_true,
    y = y_true,
    gamma = gamma,
    V = V
  )
  names(beta_tilde) <- names(beta_true)

  grad_at_tilde <- logistic_gradient(
    beta_tilde,
    Z_true,
    y_true,
    gamma,
    V
  )
  foc_resid <- max(abs(grad_at_tilde))

  if (foc_resid > 1e-6) {
    warning(sprintf(
      "First-order-condition residual %.3e for seed %d",
      foc_resid,
      seed
    ))
  }

  # ---------------------------------------------------------------------------
  # 3. Privately release (mean(u), mean(u^2)) using epsilon_mom.
  # ---------------------------------------------------------------------------

  private_moments <- release_beta_moments(
    u = u_true,
    epsilon_mom = epsilon_mom
  )

  moment_tilde <- private_moments$release
  moment_true <- private_moments$truth
  moment_noise <- private_moments$noise

  cat(sprintf(
    "  beta_true:      %s\n",
    paste(sprintf("%s=%.3f", names(beta_true), beta_true), collapse = ", ")
  ))
  cat(sprintf(
    "  beta_tilde:     %s\n",
    paste(sprintf("%s=%.3f", names(beta_tilde), beta_tilde), collapse = ", ")
  ))
  cat(sprintf(
    "  V:              %s\n",
    paste(round(V, 3L), collapse = ", ")
  ))
  cat(sprintf("  m_x_true:        %.4f\n", m_x_true))
  cat(sprintf("  kappa_x_true:    %.4f\n", kappa_x_true))
  cat(sprintf("  X true range:    [%.4f, %.4f]\n", min(x_true), max(x_true)))
  cat(sprintf(
    "  true moments:    E[u]=%.4f E[u^2]=%.4f\n",
    moment_true[1L],
    moment_true[2L]
  ))
  cat(sprintf(
    "  private moments: E[u]=%.4f E[u^2]=%.4f\n",
    moment_tilde[1L],
    moment_tilde[2L]
  ))
  cat(sprintf(
    "  K-noise:         %s\n",
    paste(round(moment_noise, 4L), collapse = ", ")
  ))

  # ---------------------------------------------------------------------------
  # 4. Initialize from the hierarchical prior predictive distribution.
  # ---------------------------------------------------------------------------

  beta_init <- rnorm(q, mean = 0, sd = sqrt(s0_sq))
  m_x_init <- rbeta(1L, a_m, b_m)
  log_kappa_x_init <- rnorm(1L, mu_log_kappa, sigma_log_kappa)
  kappa_x_init <- exp(log_kappa_x_init)

  alpha_init <- m_x_init * kappa_x_init
  beta_shape_init <- (1.0 - m_x_init) * kappa_x_init
  u_init <- draw_beta_open(n, alpha_init, beta_shape_init)
  x_init <- 2.0 * u_init - 1.0
  Z_init <- augment_design(x_init)

  eta_init <- as.vector(Z_init %*% beta_init)
  y_init <- rbinom(
    n,
    size = 1L,
    prob = stable_sigmoid(eta_init)
  )

  # ---------------------------------------------------------------------------
  # 5. Time only the sampler.
  # ---------------------------------------------------------------------------

  tstart <- proc.time()[["elapsed"]]

  raw_res <- tryCatch(
    gibbs_sampler(
      beta_tilde = beta_tilde,
      moment_tilde = moment_tilde,
      epsilon_mom = epsilon_mom,
      gamma = gamma,
      sigma_V = sigma_V,
      s0_sq = s0_sq,
      n = n,
      a_m = a_m,
      b_m = b_m,
      mu_log_kappa = mu_log_kappa,
      sigma_log_kappa = sigma_log_kappa,
      n_iter = n_iter,
      burnin = burnin,
      thin = thin,
      step_beta = step_beta,
      step_m = step_m,
      step_log_kappa = step_log_kappa,
      beta_init = beta_init,
      m_x_init = m_x_init,
      log_kappa_x_init = log_kappa_x_init,
      u_init = u_init,
      y_init = y_init,
      n_beta_proposals = n_beta_proposals
    ),
    error = function(e) {
      message("  Gibbs error: ", conditionMessage(e))
      NULL
    }
  )

  runtime <- proc.time()[["elapsed"]] - tstart

  if (is.null(raw_res))
    return(NULL)

  # ---------------------------------------------------------------------------
  # 6. Post-process outside the timed region.
  # ---------------------------------------------------------------------------

  keep <- raw_res$keep

  beta_samples <- raw_res$beta_draws_raw[keep, , drop = FALSE]
  m_x_samples <- raw_res$m_x_draws_raw[keep]
  log_kappa_samples <- raw_res$log_kappa_draws_raw[keep]
  kappa_samples <- raw_res$kappa_draws_raw[keep]

  beta_mean <- colMeans(beta_samples)
  beta_sd <- apply(beta_samples, 2L, sd)
  beta_ci <- apply(
    beta_samples,
    2L,
    quantile,
    probs = c(0.025, 0.975)
  )
  beta_covered <-
    (beta_ci[1L, ] <= beta_true) &
    (beta_true <= beta_ci[2L, ])

  m_x_mean <- mean(m_x_samples)
  m_x_sd <- sd(m_x_samples)
  m_x_ci <- as.numeric(quantile(
    m_x_samples,
    probs = c(0.025, 0.975)
  ))
  m_x_covered <-
    m_x_ci[1L] <= m_x_true && m_x_true <= m_x_ci[2L]

  kappa_mean <- mean(kappa_samples)
  kappa_sd <- sd(kappa_samples)
  kappa_ci <- as.numeric(quantile(
    kappa_samples,
    probs = c(0.025, 0.975)
  ))
  kappa_covered <-
    kappa_ci[1L] <= kappa_x_true && kappa_x_true <= kappa_ci[2L]

  ess_beta <- as.numeric(effectiveSize(mcmc(beta_samples)))
  names(ess_beta) <- colnames(beta_samples)
  ess_m <- as.numeric(effectiveSize(mcmc(m_x_samples)))
  ess_log_kappa <- as.numeric(effectiveSize(mcmc(log_kappa_samples)))
  ess_kappa <- as.numeric(effectiveSize(mcmc(kappa_samples)))

  acc_beta_rate <- raw_res$acc_beta_sweeps / n_iter
  acc_beta_prop_rate <-
    raw_res$acc_beta_props / (n_iter * n_beta_proposals)
  acc_uy_rate <- raw_res$acc_uy / (n * n_iter)
  acc_m_rate <- raw_res$acc_m / n_iter
  acc_log_kappa_rate <- raw_res$acc_log_kappa / n_iter

  pmse <- mean((beta_mean - beta_true)^2)
  tilde_se <- mean((beta_tilde - beta_true)^2)
  moment_mse <- mean((moment_tilde - moment_true)^2)

  cat(sprintf(
    paste0(
      "    seed=%d | acc_beta_sweep=%.3f | acc_beta_prop=%.3f | ",
      "acc_u/y=%.3f | acc_m=%.3f | acc_logk=%.3f | %.1fs\n"
    ),
    seed,
    acc_beta_rate,
    acc_beta_prop_rate,
    acc_uy_rate,
    acc_m_rate,
    acc_log_kappa_rate,
    runtime
  ))

  cat(sprintf(
    paste0(
      "    beta cov=(%s) ESS=(%s) | ",
      "m cov=%s ESS=%.0f | kappa cov=%s ESS=%.0f\n"
    ),
    paste(sprintf("%.0f%%", 100 * beta_covered), collapse = ","),
    paste(sprintf("%.0f", ess_beta), collapse = ","),
    ifelse(m_x_covered, "yes", "no"),
    ess_m,
    ifelse(kappa_covered, "yes", "no"),
    ess_kappa
  ))

  list(
    seed = seed,
    epsilon = epsilon,
    epsilon_op = epsilon_op,
    epsilon_mom = epsilon_mom,
    delta = delta,
    privacy_calibration = privacy,
    R_design = R_design,
    gamma = gamma,
    sigma_V = sigma_V,

    beta_true = beta_true,
    beta_tilde = beta_tilde,
    V_true = V,
    y_true = y_true,
    u_true = u_true,
    x_true = x_true,
    foc_resid = foc_resid,

    moment_true = moment_true,
    moment_tilde = moment_tilde,
    moment_noise = moment_noise,
    moment_mse = moment_mse,

    m_x_true = m_x_true,
    log_kappa_x_true = log_kappa_x_true,
    kappa_x_true = kappa_x_true,
    alpha_x_true = alpha_x_true,
    beta_shape_x_true = beta_shape_x_true,

    beta_draws = beta_samples,
    m_x_draws = m_x_samples,
    log_kappa_x_draws = log_kappa_samples,
    kappa_x_draws = kappa_samples,

    beta_mean = beta_mean,
    beta_sd = beta_sd,
    beta_ci = beta_ci,
    beta_covered = beta_covered,
    beta_ess = ess_beta,
    beta_ess_per_sec = ess_beta / runtime,

    m_x_mean = m_x_mean,
    m_x_sd = m_x_sd,
    m_x_ci = m_x_ci,
    m_x_covered = m_x_covered,
    m_x_ess = ess_m,
    m_x_ess_per_sec = ess_m / runtime,

    kappa_x_mean = kappa_mean,
    kappa_x_sd = kappa_sd,
    kappa_x_ci = kappa_ci,
    kappa_x_covered = kappa_covered,
    kappa_x_ess = ess_kappa,
    log_kappa_x_ess = ess_log_kappa,
    kappa_x_ess_per_sec = ess_kappa / runtime,

    pmse = pmse,
    tilde_se = tilde_se,

    acc_beta_rate = acc_beta_rate,
    acc_beta_prop_rate = acc_beta_prop_rate,
    acc_uy_rate = acc_uy_rate,
    acc_m_rate = acc_m_rate,
    acc_log_kappa_rate = acc_log_kappa_rate,

    final_moment_resid = raw_res$final_moment_resid,
    final_moment_gauge = raw_res$final_moment_gauge,
    runtime = runtime
  )
}

# =============================================================================
# Multi-replication study with checkpointing
# =============================================================================

rbind_fill_base <- function(rows) {
  all_names <- unique(unlist(lapply(rows, names)))

  rows <- lapply(rows, function(row) {
    missing <- setdiff(all_names, names(row))
    for (nm in missing)
      row[[nm]] <- NA
    row[all_names]
  })

  do.call(rbind, rows)
}

run_study <- function(s0_sq,
                      epsilon,
                      n,
                      n_reps,
                      n_iter = 10000L,
                      burnin = 5000L,
                      thin = 1L,
                      step_beta = 0.10,
                      step_m = 0.15,
                      step_log_kappa = 0.10,
                      n_beta_proposals = 3L) {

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

  dir.create("results_replace_one", showWarnings = FALSE, recursive = TRUE)

  # A separate directory prevents reuse of the old privacy calibration.
  # The privateMomK9010 marker identifies the joint OP and moment release.
  fstem <- sprintf(
    paste0(
      "results_replace_one/gibbs_logreg_objperturb_intercept_exact_y_betaX_",
      "privateMomK9010_",
      "s0sq%.2f_eps%.2f_n%d_p%d_q%d_nprop%d_",
      "sbeta%.3f_sm%.3f_slogk%.3f"
    ),
    s0_sq,
    epsilon,
    n,
    p,
    q,
    n_beta_proposals,
    step_beta,
    step_m,
    step_log_kappa
  )

  cat(paste0(
    "=== Gibbs objective perturbation + private Beta moments: ",
    "intercept, hierarchical Beta X, exact y ===\n"
  ))
  cat(sprintf(
    paste0(
      "  s0_sq=%.4g epsilon_total=%.4g epsilon_op=%.4g ",
      "epsilon_mom=%.4g delta=%.4g gamma=%.4g sigma_V=%.4g ",
      "n=%d p=%d q=%d reps=%d\n",
      "  m_x ~ Beta(%.3g, %.3g), ",
      "log(kappa_x) ~ N(%.3g, %.3g^2)\n"
    ),
    s0_sq,
    epsilon,
    epsilon_op,
    epsilon_mom,
    delta,
    gamma,
    sigma_V,
    n,
    p,
    q,
    n_reps,
    a_m,
    b_m,
    mu_log_kappa,
    sigma_log_kappa
  ))
  cat(sprintf(
    "  Cell base seed: %d  (rep seeds: %d to %d)\n",
    base_seed,
    seeds[1L],
    seeds[n_reps]
  ))
  cat(sprintf(
    paste0(
      "  n_iter=%d burnin=%d thin=%d n_beta_proposals=%d ",
      "step_beta=%.3f step_m=%.3f step_log_kappa=%.3f\n"
    ),
    n_iter,
    burnin,
    thin,
    n_beta_proposals,
    step_beta,
    step_m,
    step_log_kappa
  ))

  rep_ckpt <- sprintf("%s_rep%d_ckpt.rdata", fstem, seq_len(n_reps))
  results <- vector("list", n_reps)
  reps_todo <- integer(0L)

  for (k in seq_len(n_reps)) {
    if (file.exists(rep_ckpt[k])) {
      e <- new.env(parent = emptyenv())
      load(rep_ckpt[k], envir = e)
      cached <- e$rep_result
      if (!is.null(cached) &&
          isTRUE(all.equal(cached$privacy_calibration, privacy)) &&
          identical(cached$seed, seeds[k])) {
        results[k] <- list(cached)
        cat(sprintf("  Rep %d: loaded from checkpoint\n", k))
      } else {
        reps_todo <- c(reps_todo, k)
        cat(sprintf("  Rep %d: checkpoint incompatible or failed; rerunning\n", k))
      }
    } else {
      reps_todo <- c(reps_todo, k)
    }
  }

  if (length(reps_todo) > 0L) {
    ncores_env <- suppressWarnings(as.integer(
      Sys.getenv("SLURM_CPUS_PER_TASK", unset = "1")
    ))

    if (is.na(ncores_env) || ncores_env < 1L)
      ncores_env <- 1L

    ncores <- min(length(reps_todo), ncores_env)

    cat(sprintf(
      "  Running %d pending rep(s) on %d core(s)\n",
      length(reps_todo),
      ncores
    ))

    run_rep_k <- function(k) {
      res <- tryCatch(
        run_single_rep(
          s0_sq = s0_sq,
          epsilon = epsilon,
          n = n,
          seed = seeds[k],
          n_iter = n_iter,
          burnin = burnin,
          thin = thin,
          step_beta = step_beta,
          step_m = step_m,
          step_log_kappa = step_log_kappa,
          n_beta_proposals = n_beta_proposals
        ),
        error = function(e) {
          message("Rep ", k, " error: ", conditionMessage(e))
          NULL
        }
      )

      rep_result <- res
      save(rep_result, file = rep_ckpt[k])
      cat(sprintf("  [ckpt] rep %d saved\n", k))
      res
    }

    if (ncores == 1L) {
      for (k in reps_todo)
        results[k] <- list(run_rep_k(k))
    } else {
      suppressPackageStartupMessages({
        library(foreach)
        library(doParallel)
      })

      cl <- parallel::makeForkCluster(ncores)
      doParallel::registerDoParallel(cl)

      new_res <- foreach(k = reps_todo) %dopar% run_rep_k(k)

      parallel::stopCluster(cl)

      for (i in seq_along(reps_todo))
        results[reps_todo[i]] <- list(new_res[[i]])
    }
  }

  valid <- !vapply(results, is.null, logical(1L))
  n_valid <- sum(valid)
  vr <- results[valid]

  cat(sprintf(
    "\n=== SUMMARY (%d / %d reps succeeded) ===\n",
    n_valid,
    n_reps
  ))

  if (n_valid == 0L) {
    cat("All replications failed.\n")

    results_summary <- list(
      s0_sq = s0_sq,
      epsilon = epsilon,
      epsilon_op = epsilon_op,
      epsilon_mom = epsilon_mom,
      delta = delta,
      privacy_calibration = privacy,
      n = n,
      p = p,
      q = q,
      n_reps = n_reps,
      n_valid = 0L,
      results = results
    )

    save(results_summary, file = paste0(fstem, ".rdata"))
    return(invisible(NULL))
  }

  beta_cov_mat <- do.call(rbind, lapply(vr, `[[`, "beta_covered"))
  beta_ess_mat <- do.call(rbind, lapply(vr, `[[`, "beta_ess"))
  beta_ess_per_sec_mat <- do.call(
    rbind,
    lapply(vr, `[[`, "beta_ess_per_sec")
  )

  m_cov <- vapply(vr, `[[`, logical(1L), "m_x_covered")
  m_ess <- vapply(vr, `[[`, numeric(1L), "m_x_ess")
  m_ess_per_sec <- vapply(vr, `[[`, numeric(1L), "m_x_ess_per_sec")

  k_cov <- vapply(vr, `[[`, logical(1L), "kappa_x_covered")
  k_ess <- vapply(vr, `[[`, numeric(1L), "kappa_x_ess")
  k_ess_per_sec <- vapply(
    vr,
    `[[`,
    numeric(1L),
    "kappa_x_ess_per_sec"
  )

  rt_vec <- vapply(vr, `[[`, numeric(1L), "runtime")
  pmse_vec <- vapply(vr, `[[`, numeric(1L), "pmse")
  tilde_se_vec <- vapply(vr, `[[`, numeric(1L), "tilde_se")
  moment_mse_vec <- vapply(vr, `[[`, numeric(1L), "moment_mse")

  acc_beta_rate_vec <- vapply(vr, `[[`, numeric(1L), "acc_beta_rate")
  acc_beta_prop_rate_vec <- vapply(
    vr,
    `[[`,
    numeric(1L),
    "acc_beta_prop_rate"
  )
  acc_uy_rate_vec <- vapply(vr, `[[`, numeric(1L), "acc_uy_rate")
  acc_m_rate_vec <- vapply(vr, `[[`, numeric(1L), "acc_m_rate")
  acc_log_kappa_rate_vec <- vapply(
    vr,
    `[[`,
    numeric(1L),
    "acc_log_kappa_rate"
  )

  beta_cov_mean <- colMeans(beta_cov_mat)
  beta_ess_mean <- colMeans(beta_ess_mat)
  beta_ess_per_sec_mean <- colMeans(beta_ess_per_sec_mat)
  coef_names <- c("beta0", "beta1")

  for (j in seq_len(q)) {
    cat(sprintf(
      "  Coverage %s: %.2f\n",
      coef_names[j],
      beta_cov_mean[j]
    ))
  }

  for (j in seq_len(q)) {
    cat(sprintf(
      "  ESS %s: %.0f\n",
      coef_names[j],
      beta_ess_mean[j]
    ))
  }

  for (j in seq_len(q)) {
    cat(sprintf(
      "  ESS/sec %s: %.2f\n",
      coef_names[j],
      beta_ess_per_sec_mean[j]
    ))
  }

  cat(sprintf("  Coverage m_x: %.2f\n", mean(m_cov)))
  cat(sprintf("  ESS m_x: %.0f\n", mean(m_ess)))
  cat(sprintf("  ESS/sec m_x: %.2f\n", mean(m_ess_per_sec)))
  cat(sprintf("  Coverage kappa_x: %.2f\n", mean(k_cov)))
  cat(sprintf("  ESS kappa_x: %.0f\n", mean(k_ess)))
  cat(sprintf("  ESS/sec kappa_x: %.2f\n", mean(k_ess_per_sec)))
  cat(sprintf(
    "  Accept beta sweep rate (avg): %.3f\n",
    mean(acc_beta_rate_vec)
  ))
  cat(sprintf(
    "  Accept beta proposal rate (avg): %.3f\n",
    mean(acc_beta_prop_rate_vec)
  ))
  cat(sprintf(
    "  Accept u/y rate (avg): %.3f\n",
    mean(acc_uy_rate_vec)
  ))
  cat(sprintf("  Accept m_x rate (avg): %.3f\n", mean(acc_m_rate_vec)))
  cat(sprintf(
    "  Accept log(kappa_x) rate (avg): %.3f\n",
    mean(acc_log_kappa_rate_vec)
  ))
  cat(sprintf("  PMSE avg: %.4f\n", mean(pmse_vec)))
  cat(sprintf("  beta_tilde SE avg: %.4f\n", mean(tilde_se_vec)))
  cat(sprintf("  private moment MSE avg: %.6f\n", mean(moment_mse_vec)))
  cat(sprintf("  Runtime (avg): %.1f s\n", mean(rt_vec)))

  # ---------------------------------------------------------------------------
  # Per-replication CSV.
  # ---------------------------------------------------------------------------

  rows <- lapply(seq_len(n_reps), function(rep) {
    r <- results[[rep]]

    if (is.null(r)) {
      return(data.frame(
        rep = rep,
        seed = seeds[rep],
        status = "failed",
        stringsAsFactors = FALSE
      ))
    }

    row <- data.frame(
      rep = rep,
      seed = r$seed,
      status = "ok",
      epsilon_total = r$epsilon,
      epsilon_op = r$epsilon_op,
      epsilon_mom = r$epsilon_mom,
      delta = r$delta,
      runtime = r$runtime,
      foc_resid = r$foc_resid,
      pmse = r$pmse,
      tilde_se = r$tilde_se,
      moment_mse = r$moment_mse,
      mean_u_true = r$moment_true[1L],
      mean_u_private = r$moment_tilde[1L],
      mean_u2_true = r$moment_true[2L],
      mean_u2_private = r$moment_tilde[2L],
      moment_noise_1 = r$moment_noise[1L],
      moment_noise_2 = r$moment_noise[2L],
      acc_beta_rate = r$acc_beta_rate,
      acc_beta_prop_rate = r$acc_beta_prop_rate,
      acc_uy_rate = r$acc_uy_rate,
      acc_m_rate = r$acc_m_rate,
      acc_log_kappa_rate = r$acc_log_kappa_rate,
      stringsAsFactors = FALSE
    )

    for (j in seq_len(q)) {
      nm <- coef_names[j]
      row[[paste0(nm, "_true")]] <- r$beta_true[j]
      row[[paste0(nm, "_tilde")]] <- r$beta_tilde[j]
      row[[paste0(nm, "_mean")]] <- r$beta_mean[j]
      row[[paste0(nm, "_sd")]] <- r$beta_sd[j]
      row[[paste0(nm, "_ci_lo")]] <- r$beta_ci[1L, j]
      row[[paste0(nm, "_ci_hi")]] <- r$beta_ci[2L, j]
      row[[paste0(nm, "_covered")]] <- as.integer(r$beta_covered[j])
      row[[paste0(nm, "_ess")]] <- r$beta_ess[j]
      row[[paste0(nm, "_ess_per_sec")]] <- r$beta_ess_per_sec[j]
    }

    row$m_x_true <- r$m_x_true
    row$m_x_mean <- r$m_x_mean
    row$m_x_sd <- r$m_x_sd
    row$m_x_ci_lo <- r$m_x_ci[1L]
    row$m_x_ci_hi <- r$m_x_ci[2L]
    row$m_x_covered <- as.integer(r$m_x_covered)
    row$m_x_ess <- r$m_x_ess
    row$m_x_ess_per_sec <- r$m_x_ess_per_sec

    row$kappa_x_true <- r$kappa_x_true
    row$kappa_x_mean <- r$kappa_x_mean
    row$kappa_x_sd <- r$kappa_x_sd
    row$kappa_x_ci_lo <- r$kappa_x_ci[1L]
    row$kappa_x_ci_hi <- r$kappa_x_ci[2L]
    row$kappa_x_covered <- as.integer(r$kappa_x_covered)
    row$kappa_x_ess <- r$kappa_x_ess
    row$kappa_x_ess_per_sec <- r$kappa_x_ess_per_sec

    row
  })

  csv_df <- rbind_fill_base(rows)

  write.csv(
    csv_df,
    file = paste0(fstem, "_summary.csv"),
    row.names = FALSE
  )

  results_summary <- list(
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
    gamma = gamma,
    sigma_V = sigma_V,
    R_design = R_design,
    a_m = a_m,
    b_m = b_m,
    mu_log_kappa = mu_log_kappa,
    sigma_log_kappa = sigma_log_kappa,
    method = paste0(
      "gibbs_objective_perturbation_plus_Knorm_moments_",
      "intercept_hierarchical_betaX_full_augmentation_exact_y"
    ),
    n_reps = n_reps,
    n_valid = n_valid,
    seeds = seeds,
    n_iter = n_iter,
    burnin = burnin,
    thin = thin,
    n_beta_proposals = n_beta_proposals,
    step_beta = step_beta,
    step_m = step_m,
    step_log_kappa = step_log_kappa,

    beta_cov_mean = beta_cov_mean,
    beta_ess_mean = beta_ess_mean,
    beta_ess_per_sec_mean = beta_ess_per_sec_mean,

    m_x_coverage = mean(m_cov),
    m_x_ess_mean = mean(m_ess),
    m_x_ess_per_sec_mean = mean(m_ess_per_sec),

    kappa_x_coverage = mean(k_cov),
    kappa_x_ess_mean = mean(k_ess),
    kappa_x_ess_per_sec_mean = mean(k_ess_per_sec),

    pmse_avg = mean(pmse_vec),
    tilde_se_avg = mean(tilde_se_vec),
    moment_mse_avg = mean(moment_mse_vec),
    runtime_avg = mean(rt_vec),

    acc_beta_avg = mean(acc_beta_rate_vec),
    acc_beta_prop_avg = mean(acc_beta_prop_rate_vec),
    acc_uy_avg = mean(acc_uy_rate_vec),
    acc_m_avg = mean(acc_m_rate_vec),
    acc_log_kappa_avg = mean(acc_log_kappa_rate_vec),

    results = results
  )

  save(results_summary, file = paste0(fstem, ".rdata"))

  for (k in seq_len(n_reps)) {
    if (file.exists(rep_ckpt[k]))
      file.remove(rep_ckpt[k])
  }

  cat(sprintf("Saved: %s.rdata\n", fstem))
  cat(sprintf("Saved: %s_summary.csv\n", fstem))

  invisible(results_summary)
}

# =============================================================================
# Main
# =============================================================================

cat(sprintf(
  paste0(
    "Running hierarchical Beta-X intercept model with objective ",
    "perturbation and private moments: ",
    "s0_sq=%.4g epsilon=%.4g n=%d p=%d q=%d n_reps=%d\n"
  ),
  s0_sq_arg,
  epsilon_arg,
  n_arg,
  p_arg,
  q_arg,
  n_reps
))

run_study(
  s0_sq = s0_sq_arg,
  epsilon = epsilon_arg,
  n = n_arg,
  n_reps = n_reps,
  step_beta = step_beta_arg,
  step_m = step_m_arg,
  step_log_kappa = step_log_kappa_arg,
  n_beta_proposals = n_beta_proposals
)

cat("Job completed at:", format(Sys.time()), "\n")

