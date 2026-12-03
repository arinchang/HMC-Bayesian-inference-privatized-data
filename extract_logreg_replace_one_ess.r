# =============================================================================
# extract_logreg_replace_one_ess.r
#
# ESS and ESS/sec for beta0/beta1 from the REPLACE-ONE calibration logreg
# sweeps (results_replace_one/):
#   Gibbs:              private_gibbs_logreg_replace_one.r   (nprop100, sbeta0.300)
#   HMC (centered):     private_hmc_logreg_replace_one.r
#   HMC (non-centered): private_hmc_logreg_objective_perturb_noncentered_replace_one.r
#
# Columns: method, s0_sq, epsilon, n, param, ess, ess_per_sec
#   HMC:   ess = beta_ess_mean[j] / 4  (per chain; Stan reports total over 4 chains)
#   Gibbs: ess = beta_ess_mean[j]      (already per chain)
# All values are means over the 10 reps (same convention as the moments plots).
# =============================================================================

RESULTS_DIR  <- "results_replace_one"
S0_SQ_VALS   <- c(0.1, 0.5, 1.0, 2.0, 5.0)
EPSILON_VALS <- c(0.1, 0.3, 1.0, 3.0, 10.0)
N_VALS       <- c(100L, 200L, 500L, 1000L, 2000L)
PARAM_NAMES  <- c("beta0", "beta1")
N_CHAINS     <- 4L

HMC_VARIANTS <- c("HMC replace-one"    = "",
                  "HMC replace-one nc" = "noncentered_")

rows <- list()
add <- function(method, s0, eps, n_val, ess, eps_sec) {
  for (j in seq_along(PARAM_NAMES))
    rows[[length(rows) + 1L]] <<- list(method = method, s0_sq = s0, epsilon = eps,
                                       n = n_val, param = PARAM_NAMES[j],
                                       ess = ess[j], ess_per_sec = eps_sec[j])
}

for (s0 in S0_SQ_VALS) for (eps in EPSILON_VALS) for (n_val in N_VALS) {

  for (m in names(HMC_VARIANTS)) {
    p <- file.path(RESULTS_DIR, sprintf(paste0(
      "hmc_logreg_objperturb_full_intercept_betaX_privateMomK9010_",
      HMC_VARIANTS[[m]], "s0sq%.2f_eps%.2f_n%d_p1_q2.rds"), s0, eps, n_val))
    if (file.exists(p)) {
      o <- readRDS(p)
      if (isTRUE(o$n_valid > 0)) {
        ess_pc <- o$beta_ess_mean / N_CHAINS
        add(m, s0, eps, n_val, ess_pc, ess_pc / o$runtime_avg)
      }
    }
  }

  gp <- Sys.glob(file.path(RESULTS_DIR, sprintf(paste0(
    "gibbs_logreg_objperturb_intercept_exact_y_betaX_privateMomK9010_",
    "s0sq%.2f_eps%.2f_n%d_p1_q2_nprop100_sbeta0.300_*.rdata"), s0, eps, n_val)))
  gp <- gp[!grepl("_ckpt\\.rdata$", gp)]
  if (length(gp) > 0) {
    e <- new.env(parent = emptyenv()); load(gp[1], envir = e)
    rs <- e$results_summary
    add("Gibbs replace-one", s0, eps, n_val, rs$beta_ess_mean, rs$beta_ess_per_sec_mean)
  }
}

df <- do.call(rbind, lapply(rows, as.data.frame))
out <- "logreg_replace_one_ess.csv"
write.csv(df, out, row.names = FALSE)
cat(sprintf("Written %d rows to %s\n", nrow(df), out))
print(table(df$method, df$param))
