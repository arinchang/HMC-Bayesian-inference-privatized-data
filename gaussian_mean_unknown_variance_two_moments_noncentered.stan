// Non-centered version of the SAME posterior as the centered model.
// x_i = theta + sqrt(sigma2) * z_i, with z_i ~ N(0,1).
// Uses the identical joint Gaussian mechanism and priors.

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
  vector[n] z;       // NON-CENTERED standard-normal latent observations
}
transformed parameters {
  real clipped_mean;
  real clipped_second_moment;
  {
    real sum_u = 0;
    real sum_u2 = 0;
    real sigma = sqrt(sigma2);
    for (i in 1:n) {
      real x_i = theta + sigma * z[i];
      real u;
      if (x_i < -C)
        u = -C;
      else if (x_i > C)
        u = C;
      else
        u = x_i;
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
  z ~ std_normal();
  sdp[1] ~ normal(clipped_mean, gaussian_sd);
  sdp[2] ~ normal(clipped_second_moment, gaussian_sd);
}
