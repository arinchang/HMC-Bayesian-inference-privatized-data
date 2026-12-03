// =============================================================================
// Bayesian Linear Regression with Differentially Private Sufficient Statistics
// Full model from Section 6.1 of linreg_reference.tex.
//
// Model:
//   x_i | mu, Phi      ~ N_p(mu, Phi^{-1})
//   y_i | x_i, beta, tau ~ N((1, x_i)' beta, tau^{-1})
//
// Priors:
//   beta | tau ~ N_{p+1}(m_beta, tau^{-1} V^{-1})     (precision = tau * V)
//   tau        ~ Gamma(a_tau/2, b_tau/2)               (shape, rate)
//   mu         ~ N_p(theta, Sigma_mu)
//   Phi        ~ Wishart_p(nu_phi, W_phi)
//
// Privacy (Gaussian mechanism; same sufficient stats as linreg_private.stan):
//   x0_tilde_i = clamp(x_i, C) / C  in [-1,1]^p
//   y_tilde_i  = clamp(y_i, C) / C  in [-1,1]
//   x_tilde_i  = (1, x0_tilde_i')   in R^{p+1}
//
//   Sufficient stats (d = (p+1) + 1 + p*(p+3)/2 = 9 for p=2):
//     s[1:(p+1)]   = sum_i x_tilde_i * y_tilde_i            (X_tilde' y_tilde)
//     s[p+2]       = sum_i y_tilde_i^2                       (y_tilde' y_tilde)
//     s[(p+3):d]   = upper tri of X_tilde'X_tilde, excluding (1,1)
//
//   sdp ~ N(s, sigma_dp^2 * I_d)
// =============================================================================

functions {

  real clamp_scalar(real x, real C) {
    return fmin(C, fmax(-C, x));
  }

  // Sufficient statistics from latent (x0, y_lat). Identical layout to
  // linreg_private.stan so that privacy calibration matches.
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
        x_tilde[i, j+1] = x0_tilde[i, j];
      }
    }

    // Block 1: X_tilde' y_tilde  (indices 1 to p+1)
    for (k in 1:(p+1)) {
      for (i in 1:n) {
        s[k] += x_tilde[i, k] * y_tilde[i];
      }
    }

    // Block 2: y_tilde' y_tilde  (index p+2)
    for (i in 1:n) {
      s[p+2] += y_tilde[i]^2;
    }

    // Block 3: upper tri of X_tilde'X_tilde, excluding (1,1)
    {
      int idx = p + 3;
      for (r in 1:(p+1)) {
        for (c in r:(p+1)) {
          if (r == 1 && c == 1) continue;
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
  int<lower=1> n;                       // number of observations
  int<lower=1> p;                       // number of predictors (excl. intercept)
  int<lower=1> d;                       // dimension of sufficient stats (9 for p=2)
  vector[d]    sdp;                     // privatized sufficient statistics
  real<lower=0> C;                      // clamp bound
  real<lower=0> sigma_dp;               // Gaussian mechanism noise std dev

  // Hyperparameters (paper: m=0, V=I, a=b=2, theta=0, Sigma=I, nu=p, W=I)
  vector[p+1]        m_beta;            // prior mean for beta
  matrix[p+1, p+1]   V;                 // beta precision factor: prec(beta|tau) = tau * V
  real<lower=0>      a_tau;             // tau ~ Gamma(a_tau/2, b_tau/2)
  real<lower=0>      b_tau;
  vector[p]          theta_mu;          // prior mean for mu
  matrix[p, p]       L_Sigma_mu;        // lower-Cholesky of Sigma_mu (prior cov of mu)
  real<lower=0>      nu_phi;            // Wishart df for Phi (must be > p-1)
  matrix[p, p]       W_phi;             // Wishart scale matrix for Phi
}

parameters {
  vector[p+1]      beta;                // regression coefficients
  real<lower=0>    tau;                 // response precision
  vector[p]        mu;                  // predictor mean
  cov_matrix[p]    Phi;                 // predictor precision matrix
  matrix[n, p]     x0;                  // latent unclamped predictors
  vector[n]        y_lat;               // latent unclamped responses
}

model {
  // --- Priors ---
  tau  ~ gamma(a_tau / 2.0, b_tau / 2.0);
  beta ~ multi_normal_prec(m_beta, tau * V);
  mu   ~ multi_normal_cholesky(theta_mu, L_Sigma_mu);
  Phi  ~ wishart(nu_phi, W_phi);

  // --- Latent predictors: x_i ~ N_p(mu, Phi^{-1}) ---
  for (i in 1:n) {
    x0[i] ~ multi_normal_prec(mu, Phi);
  }

  // --- Likelihood: y_i | x_i, beta, tau ~ N((1, x_i)' beta, tau^{-1}) ---
  {
    vector[n] y_mean;
    real      sigma = 1.0 / sqrt(tau);
    for (i in 1:n) {
      y_mean[i] = beta[1];
      for (j in 1:p) {
        y_mean[i] += x0[i, j] * beta[j+1];
      }
    }
    y_lat ~ normal(y_mean, sigma);
  }

  // --- Privacy mechanism: sdp ~ N(s(x0, y_lat), sigma_dp^2 * I_d) ---
  {
    vector[d] s = compute_s(x0, y_lat, C, n, p);
    sdp ~ normal(s, sigma_dp);
  }
}

generated quantities {
  vector[d] s_rep = compute_s(x0, y_lat, C, n, p);
}
