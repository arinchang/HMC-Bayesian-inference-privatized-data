// =============================================================================
// Non-centered full-data augmentation for Bayesian logistic regression with:
//   1. an objective-perturbed optimizer beta_tilde; and
//   2. a K-norm release of (mean(u), mean(u^2)).
//
// Non-centered coordinates:
//   beta       = sqrt(s0_sq) * z_beta,
//   log(kappa) = mu_log_kappa + sigma_log_kappa * z_kappa,
//   T_i        = logit(u_i) = mu_T + sigma_T * z_x[i],
//   y_cont[i]  = mu_y[i] + sigma_y[i] * z_y[i].
//
// The standardized logit-Beta coordinate z_x is not normally distributed.
// Its exact density is obtained from the Beta density and the Jacobian
//   du_i/dz_x[i] = sigma_T * u_i * (1-u_i).
// =============================================================================

functions {
  // Minkowski functional of the two-dimensional sensitivity body for
  // q(u)=(u,u^2), u in [0,1].
  real k_norm_moment_gauge(vector v) {
    real a = v[1];
    real b = v[2];

    // The sensitivity body is centrally symmetric. Reflect to a >= 0.
    if (a < 0.0) {
      a = -a;
      b = -b;
    }

    if (a == 0.0)
      return 4.0 * abs(b);

    if (b >= 0.5 * a && b <= 1.5 * a) {
      real out = a;
      real candidate_1 = square(a) / b;
      real candidate_2 = square(a) / (2.0 * a - b);

      if (candidate_1 > out)
        out = candidate_1;
      if (candidate_2 > out)
        out = candidate_2;

      return out;
    }

    if (2.0 * a > 4.0 * abs(b - a))
      return 2.0 * a;

    return 4.0 * abs(b - a);
  }
}

data {
  int<lower=1> n;
  int<lower=1> p;                    // must equal 1
  int<lower=2> q;                    // must equal p+1=2

  vector[q] beta_tilde;

  // Private K-norm release of (mean(u),mean(u^2)). The release itself is
  // unconstrained because privacy noise can move it outside the moment space.
  vector[2] moment_tilde;
  real<lower=0> epsilon_mom;

  real<lower=0> s0_sq;
  real<lower=0> gamma;
  real<lower=0> sigma_V;

  real<lower=0> a_m;
  real<lower=0> b_m;
  real mu_log_kappa;
  real<lower=0> sigma_log_kappa;
}

transformed data {
  if (p != 1)
    reject("This Beta-X implementation requires p=1; found p=", p);
  if (q != p + 1)
    reject("q must equal p+1; found q=", q, " and p=", p);
}

parameters {
  vector[q] z_beta;
  real<lower=0,upper=1> m_x;
  real z_kappa;
  vector[n] z_x;
  vector[n] z_y;
}

transformed parameters {
  vector[q] beta = sqrt(s0_sq) * z_beta;

  real log_kappa_x =
    mu_log_kappa + sigma_log_kappa * z_kappa;
  real<lower=0> kappa_x = exp(log_kappa_x);
  real<lower=0> alpha_x = m_x * kappa_x;
  real<lower=0> beta_shape_x = (1.0 - m_x) * kappa_x;

  // Mean and variance of logit(U) for U ~ Beta(alpha_x,beta_shape_x).
  real mu_T = digamma(alpha_x) - digamma(beta_shape_x);
  real<lower=0> sigma_T =
    sqrt(trigamma(alpha_x) + trigamma(beta_shape_x));

  vector[n] T = rep_vector(mu_T, n) + sigma_T * z_x;
  vector<lower=0,upper=1>[n] u = inv_logit(T);
  vector[n] x = 2.0 * u - rep_vector(1.0, n);

  vector[n] eta = rep_vector(beta[1], n) + beta[2] * x;
  vector<lower=0,upper=1>[n] mu_y = inv_logit(eta);
  vector<lower=0>[n] sigma_y;
  vector[n] y_cont;

  for (i in 1:n) {
    sigma_y[i] = sqrt(mu_y[i] * (1.0 - mu_y[i]) + 1e-6);
    y_cont[i] = mu_y[i] + sigma_y[i] * z_y[i];
  }
}

model {
  // Exact non-centered priors for beta and log(kappa_x).
  z_beta ~ std_normal();
  m_x ~ beta(a_m, b_m);
  z_kappa ~ std_normal();

  // Exact density of z_x induced by U ~ Beta(alpha_x,beta_shape_x) and
  // U = inv_logit(mu_T + sigma_T*z_x).  Combining the Beta density with
  // log|du/dz_x| gives
  //   alpha*log(u) + beta_shape*log(1-u)
  //   - lbeta(alpha,beta_shape) + log(sigma_T).
  // The stable log-inverse-logit functions avoid evaluating log(0).
  for (i in 1:n) {
    target +=
      alpha_x * log_inv_logit(T[i])
      + beta_shape_x * log1m_inv_logit(T[i])
      - lbeta(alpha_x, beta_shape_x)
      + log(sigma_T);
  }

  // The Gaussian relaxation becomes exactly standard normal in z_y after
  // including the change-of-variables Jacobian dy_cont/dz_y = sigma_y.
  z_y ~ std_normal();

  // ---------------------------------------------------------------------------
  // K-norm likelihood for the private first and second moments of u.
  // moment_tilde = (mean(u),mean(u^2)) + N_K/(epsilon_mom*n).
  // ---------------------------------------------------------------------------
  {
    vector[2] moment_implied_noise;

    moment_implied_noise[1] =
      epsilon_mom * (n * moment_tilde[1] - sum(u));
    moment_implied_noise[2] =
      epsilon_mom * (n * moment_tilde[2] - dot_self(u));

    target += -k_norm_moment_gauge(moment_implied_noise);
  }

  // Objective-perturbation likelihood and change-of-variables Jacobian.
  {
    matrix[n,q] Z;
    vector[n] eta_tilde;
    vector[n] mu_tilde;
    vector[q] V_impl;

    for (i in 1:n) {
      Z[i,1] = 1.0;
      Z[i,2] = x[i];
    }

    eta_tilde = Z * beta_tilde;
    mu_tilde = inv_logit(eta_tilde);

    V_impl = -(Z' * (mu_tilde - y_cont) + gamma * beta_tilde);
    target += -0.5 / square(sigma_V) * dot_self(V_impl);

    {
      vector[n] w = mu_tilde .* (1.0 - mu_tilde);
      matrix[n,q] Z_w;

      for (i in 1:n)
        Z_w[i] = sqrt(w[i]) * Z[i];

      {
        matrix[q,q] H = crossprod(Z_w) + gamma * identity_matrix(q);
        matrix[q,q] L_H = cholesky_decompose(H);
        target += 2.0 * sum(log(diagonal(L_H)));
      }
    }
  }
}

generated quantities {
  vector[q] V_implied;
  vector[2] moment_implied_noise;

  real log_op_lik;
  real log_moment_lik;
  real moment_gauge;
  real log_det_H;
  real log_y_lik;
  real log_x_lik;
  real log_zx_density;
  real log_zy_density = std_normal_lpdf(z_y);

  real latent_mean_u = mean(u);
  real latent_mean_u2 = dot_self(u) / n;

  // Population moments of X=2U-1 under the current population parameters.
  real x_pop_mean = 2.0 * m_x - 1.0;
  real x_pop_sd =
    2.0 * sqrt(m_x * (1.0 - m_x) / (kappa_x + 1.0));

  moment_implied_noise[1] =
    epsilon_mom * (n * moment_tilde[1] - sum(u));
  moment_implied_noise[2] =
    epsilon_mom * (n * moment_tilde[2] - dot_self(u));
  moment_gauge = k_norm_moment_gauge(moment_implied_noise);
  log_moment_lik = -moment_gauge;

  {
    matrix[n,q] Z;
    vector[n] eta_tilde;
    vector[n] mu_tilde;
    vector[n] w;
    matrix[n,q] Z_w;
    matrix[q,q] H;
    matrix[q,q] L_H;

    for (i in 1:n) {
      Z[i,1] = 1.0;
      Z[i,2] = x[i];
    }

    eta_tilde = Z * beta_tilde;
    mu_tilde = inv_logit(eta_tilde);
    V_implied = -(Z' * (mu_tilde - y_cont) + gamma * beta_tilde);

    w = mu_tilde .* (1.0 - mu_tilde);
    for (i in 1:n)
      Z_w[i] = sqrt(w[i]) * Z[i];

    H = crossprod(Z_w) + gamma * identity_matrix(q);
    L_H = cholesky_decompose(H);
    log_det_H = 2.0 * sum(log(diagonal(L_H)));
    log_op_lik =
      -0.5 / square(sigma_V) * dot_self(V_implied) + log_det_H;
  }

  // Original-coordinate likelihood values retained for comparison with the
  // centered model.  The transformed-coordinate target contributions also
  // contain their respective Jacobians.
  {
    real acc_y = 0.0;
    real acc_x = 0.0;
    real acc_zx = 0.0;

    for (i in 1:n) {
      acc_y += normal_lpdf(y_cont[i] | mu_y[i], sigma_y[i]);
      acc_x +=
        (alpha_x - 1.0) * log_inv_logit(T[i])
        + (beta_shape_x - 1.0) * log1m_inv_logit(T[i])
        - lbeta(alpha_x, beta_shape_x);
      acc_zx +=
        alpha_x * log_inv_logit(T[i])
        + beta_shape_x * log1m_inv_logit(T[i])
        - lbeta(alpha_x, beta_shape_x)
        + log(sigma_T);
    }

    log_y_lik = acc_y;
    log_x_lik = acc_x;
    log_zx_density = acc_zx;
  }
}
