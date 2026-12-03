// Centered full-data-augmentation model for two jointly private moments.
// sigma2 ~ Inv-Gamma(shape=ig_shape, scale=ig_scale).
// The Gaussian mechanism releases q(x) = (mean(clamp(x,C)), mean(clamp(x,C)^2)).
// Both coordinates share the same per-coordinate SD, calibrated to the
// joint L2 sensitivity, and form ONE (epsilon, delta)-DP release.

data {
  int<lower=2> n;
  vector[2] sdp;
  real<lower=0> s0_sq;
  real<lower=0> ig_shape;
  real<lower=0> ig_scale;
  real<lower=0> gaussian_sd;
  real<lower=0> C;
}
parameters {
  real theta;
  real<lower=0> sigma2;
  vector[n] x;       // CENTERED latent observations
}
transformed parameters {
  real clipped_mean;
  real clipped_second_moment;
  {
    real sum_u = 0;
    real sum_u2 = 0;
    for (i in 1:n) {
      real u;
      if (x[i] < -C)
        u = -C;
      else if (x[i] > C)
        u = C;
      else
        u = x[i];
      sum_u += u;
      sum_u2 += square(u);
    }
    clipped_mean = sum_u / n;
    clipped_second_moment = sum_u2 / n;
  }
}
model {
  theta ~ normal(0, sqrt(s0_sq));
  sigma2 ~ inv_gamma(ig_shape, ig_scale);
  x ~ normal(theta, sqrt(sigma2));
  sdp[1] ~ normal(clipped_mean, gaussian_sd);
  sdp[2] ~ normal(clipped_second_moment, gaussian_sd);
}
