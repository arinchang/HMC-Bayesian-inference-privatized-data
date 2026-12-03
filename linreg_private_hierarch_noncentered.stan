// =============================================================================
// Bayesian Linear Regression with Differentially Private Sufficient Statistics
// Fully non-centered Gaussian hierarchy.
//
// Original hierarchical model:
//   x_i | mu, Phi          ~ N_p(mu, Phi^{-1})
//   y_i | x_i, beta, tau   ~ N((1, x_i)' beta, tau^{-1})
//
// Priors:
//   beta | tau ~ N_{p+1}(m_beta, tau^{-1} V^{-1})
//   tau        ~ Gamma(a_tau/2, b_tau/2)       (shape, rate)
//   mu         ~ N_p(theta_mu, Sigma_mu)
//   Phi        ~ Wishart_p(nu_phi, W_phi)
//
// Non-centered representation:
//   beta_raw ~ N(0, I)
//   beta     = m_beta + tau^{-1/2} V^{-1/2} beta_raw
//
//   mu_raw   ~ N(0, I)
//   mu       = theta_mu + L_Sigma_mu mu_raw
//
//   x0_raw_i ~ N(0, I)
//   x_i      = mu + L_Phi^{-T} x0_raw_i,
//              where Phi = L_Phi L_Phi'
//
//   y_raw_i  ~ N(0, 1)
//   y_i      = (1, x_i)' beta + tau^{-1/2} y_raw_i
//
// Privacy mechanism and sufficient-statistic layout are identical to the
// centered model.
// =============================================================================

functions {

  real clamp_scalar(real x, real C) {
    return fmin(C, fmax(-C, x));
  }

  // Sufficient statistics from latent (x0, y_lat). The layout is identical
  // to linreg_private_hierarch.stan.
  vector compute_s(matrix x0, vector y_lat, real C, int n, int p) {
    int d = (p + 1) + 1 + p * (p + 3) / 2;
    vector[d] s = rep_vector(0.0, d);

    matrix[n, p]   x0_tilde;
    matrix[n, p+1] x_tilde;
    vector[n]      y_tilde;

    for (i in 1:n) {
      y_tilde[i] = clamp_scalar(y_lat[i], C) / C;
      for (j in 1:p) {
        x0_tilde[i, j] = clamp_scalar(x0[i, j], C) / C;
      }

      x_tilde[i, 1] = 1.0;
      for (j in 1:p) {
        x_tilde[i, j + 1] = x0_tilde[i, j];
      }
    }

    // Block 1: X_tilde' y_tilde, indices 1,...,p+1.
    for (k in 1:(p + 1)) {
      for (i in 1:n) {
        s[k] += x_tilde[i, k] * y_tilde[i];
      }
    }

    // Block 2: y_tilde' y_tilde, index p+2.
    for (i in 1:n) {
      s[p + 2] += square(y_tilde[i]);
    }

    // Block 3: upper triangle of X_tilde'X_tilde, excluding (1,1).
    {
      int idx = p + 3;
      for (r in 1:(p + 1)) {
        for (c in r:(p + 1)) {
          if (r == 1 && c == 1) {
            continue;
          }
          for (i in 1:n) {
            s[idx] += x_tilde[i, r] * x_tilde[i, c];
          }
          idx += 1;
        }
      }
    }

    return s;
  }
}

data {
  int<lower=1> n;
  int<lower=1> p;
  int<lower=1> d;
  vector[d] sdp;
  real<lower=0> C;
  real<lower=0> sigma_dp;

  vector[p+1]      m_beta;
  matrix[p+1, p+1] V;
  real<lower=0>    a_tau;
  real<lower=0>    b_tau;
  vector[p]        theta_mu;
  matrix[p, p]     L_Sigma_mu;
  real<lower=0>    nu_phi;
  matrix[p, p]     W_phi;
}

transformed data {
  int d_expected = (p + 1) + 1 + p * (p + 3) / 2;
  matrix[p+1, p+1] L_V = cholesky_decompose(V);

  if (d != d_expected) {
    reject("d has the wrong value: expected ", d_expected, ", received ", d);
  }
  if (C <= 0) {
    reject("C must be strictly positive.");
  }
  if (sigma_dp <= 0) {
    reject("sigma_dp must be strictly positive.");
  }
  if (a_tau <= 0 || b_tau <= 0) {
    reject("a_tau and b_tau must be strictly positive.");
  }
  if (nu_phi <= p - 1) {
    reject("nu_phi must be greater than p - 1.");
  }
}

parameters {
  // Parameters that are not Gaussian location-scale descendants.
  real<lower=0> tau;
  cov_matrix[p] Phi;

  // Standard-normal non-centered variables.
  vector[p+1] beta_raw;
  vector[p]   mu_raw;
  matrix[n, p] x0_raw;
  vector[n]    y_raw;
}

transformed parameters {
  vector[p+1] beta;
  vector[p]   mu;
  row_vector[p+1] beta_scaled_row;

  // If V = L_V L_V', then (beta_raw' / L_V)' = L_V^{-T} beta_raw,
  // whose covariance is V^{-1}.
  beta_scaled_row = mdivide_right_tri_low(beta_raw', L_V);
  beta = m_beta + beta_scaled_row' / sqrt(tau);

  mu = theta_mu + L_Sigma_mu * mu_raw;
}

model {
  matrix[p, p] L_Phi = cholesky_decompose(Phi);
  matrix[n, p] x0;
  vector[n] y_mean;
  vector[n] y_lat;

  // Reconstruct latent predictors. For each row z_i',
  // z_i' / L_Phi = z_i' L_Phi^{-1}; after transposing this is
  // L_Phi^{-T} z_i, with covariance Phi^{-1}.
  for (i in 1:n) {
    x0[i] = mu' + mdivide_right_tri_low(x0_raw[i], L_Phi);
  }

  y_mean = rep_vector(beta[1], n) + x0 * beta[2:(p + 1)];
  y_lat  = y_mean + y_raw / sqrt(tau);

  // Priors on the remaining centered parameters.
  tau ~ gamma(a_tau / 2.0, b_tau / 2.0);
  Phi ~ wishart(nu_phi, W_phi);

  // Independent standard-normal priors define the non-centered hierarchy.
  beta_raw ~ std_normal();
  mu_raw   ~ std_normal();
  to_vector(x0_raw) ~ std_normal();
  y_raw ~ std_normal();

  // Differential-privacy observation model.
  sdp ~ normal(compute_s(x0, y_lat, C, n, p), sigma_dp);
}

generated quantities {
  vector[d] s_rep;

  // Reconstruct only what is needed for the posterior predictive sufficient
  // statistic. Keeping x0 and y_lat local avoids writing a second full copy of
  // all latent variables to the CmdStan CSV output.
  {
    matrix[p, p] L_Phi = cholesky_decompose(Phi);
    matrix[n, p] x0;
    vector[n] y_mean;
    vector[n] y_lat;

    for (i in 1:n) {
      x0[i] = mu' + mdivide_right_tri_low(x0_raw[i], L_Phi);
    }

    y_mean = rep_vector(beta[1], n) + x0 * beta[2:(p + 1)];
    y_lat  = y_mean + y_raw / sqrt(tau);
    s_rep  = compute_s(x0, y_lat, C, n, p);
  }
}
