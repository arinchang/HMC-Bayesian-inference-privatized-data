#!/usr/bin/env Rscript
# Extract the analytic-Gaussian-calibration hierarch results (Gibbs + Stan
# centered + Stan non-centered) to a CSV in the same format as hierarch_results.csv.
# Sources: private_gibbs_linreg_hierarch_analytic.r,
#          private_hmc_linreg_stan_hierarch_analytic.r,
#          private_hmc_linreg_stan_hierarch_noncentered_analytic.R
# One row per (method, epsilon, n, sigma_sq, beta_idx); beta_idx = 1,2,3.
# ess_* columns are MEDIANS across chains; *_mean columns keep the original means.

# Run from the repository root.
rows <- list()

patterns <- c(
  gibbs           = "results_analytic_gaussian/gibbs_linreg_hierarch_eps*_sigma_sq*.rdata",
  hmc             = "results_analytic_gaussian/hmc_linreg_hierarch_eps*_sigma_sq*.rdata",
  hmc_noncentered = "results_analytic_gaussian/hmc_linreg_hierarch_noncentered_eps*_sigma_sq*.rdata"
)
for (method in names(patterns)) {
  files <- sort(Sys.glob(patterns[[method]]))
  files <- files[!grepl("ckpt|bench", files)]

  for (f in files) {
    e <- new.env(); load(f, envir = e); s <- e$results_summary
    # Median across chains (robust to a single chain whose coda ESS blows up,
    # e.g. hmc_noncentered eps0.1 n100 sigma_sq1 chain 4: two extreme draws
    # inflate the sample variance -> ESS ~106k from 5000 draws).
    vr      <- Filter(Negate(is.null), s$results)
    ess_b   <- do.call(rbind, lapply(vr, `[[`, "ess_beta"))        # chains x 3
    ess_s   <- vapply(vr, `[[`, numeric(1), "ess_sigma_sq")
    rt      <- vapply(vr, `[[`, numeric(1), "runtime")
    med_ess_b  <- apply(ess_b, 2, median)
    med_eps_b  <- apply(ess_b / rt, 2, median)
    med_ess_s  <- median(ess_s)
    med_eps_s  <- median(ess_s / rt)
    for (b in seq_along(s$ess_beta)) {
      rows[[length(rows) + 1]] <- data.frame(
        method               = method,
        epsilon              = s$epsilon,
        n                    = s$n,
        sigma_sq             = s$true_sigma_sq,
        beta_idx             = b,
        ess_beta             = med_ess_b[b],      # median over chains
        ess_per_sec_beta     = med_eps_b[b],      # median of per-chain ESS/runtime
        ess_sigma_sq         = med_ess_s,
        ess_per_sec_sigma_sq = med_eps_s,
        ess_beta_mean             = s$ess_beta[b],         # original mean-based values
        ess_per_sec_beta_mean     = s$ess_per_sec_beta[b],
        ess_sigma_sq_mean         = s$ess_sigma_sq,
        ess_per_sec_sigma_sq_mean = s$ess_per_sec_sigma_sq,
        cov_beta             = as.integer(s$cov_beta[b]),
        cov_sigma_sq         = as.integer(s$cov_sigma_sq),
        n_valid              = s$n_valid,
        divergences          = if (is.null(s$divergences)) NA else s$divergences
      )
    }
  }
}

df <- do.call(rbind, rows)
write.csv(df, "hierarch_analytic_results.csv", row.names = FALSE)
cat(sprintf("Wrote %d rows\n", nrow(df))); print(table(df$method))
