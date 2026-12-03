# Data-augmentation MCMC for differentially private Bayesian inference

Code to reproduce the ESS/sec comparisons of Gibbs (data augmentation) and
Stan HMC samplers, centered and non-centered, on three differentially private
models:

| Figure | Model |
|---|---|
| `figures/unknown_variance_analytic_ess_per_sec_theta_combined_compact.png` | Gaussian mean, unknown variance, two private moments (analytic Gaussian mechanism) |
| `figures/hierarch_analytic_ess_per_sec_beta1.png` | Hierarchical linear regression (analytic Gaussian mechanism) |
| `figures/logreg_ess_per_sec_b1_intercept_betaX_replace_one_no_n200.png` | Logistic regression, objective perturbation + private moments (replace-one calibration) |

Each experiment has three stages:

1. **Simulate**: an R script runs one grid cell (one set of privacy and model parameters). A `create_job_*.sh` script submits one SLURM job per cell.
2. **Extract**: for two of the experiments, an R script gathers the per-cell results into one CSV.
3. **Plot**: a Python script draws the heatmaps.

The summary data behind each figure is included (see [Included data](#included-data)), so you can redraw the figures without rerunning the simulations.

## Requirements

- **R** (developed with 4.2.2 and 4.4), with the packages `cmdstanr`, `posterior`, `coda`, `MASS`, `foreach` and `doParallel`
- **CmdStan**, installed through `cmdstanr::install_cmdstan()`, for the Stan scripts
- **Python 3** with `numpy`, `pandas` and `matplotlib`
- **SLURM** for the `create_job_*.sh` launchers. You can also call the R scripts directly with `Rscript` (the arguments are listed below).

Run everything from the repository root. The scripts use relative paths and compile the `.stan` files from the current directory.

### Configuring the SLURM launchers

The launchers were written for a Purdue RCAC cluster. Before submitting:

- set your SLURM account: `export ACCOUNT=<your_account>` (or edit `ACCOUNT=` in the script)
- check `PARTITION`, `--qos`, and the `module load r/...` line for your cluster
- if your R packages live in a user library, uncomment the `R_LIBS_USER` line

Each launcher skips grid cells whose result file already exists. The checkpoint-aware launchers resubmit themselves when they hit the time limit, but only if the run made progress.

## 1. Gaussian mean with unknown variance

Grid: `ratio = E[sigma^2]/s0^2` in {0.001, 0.01, 0.1, 1, 10}, epsilon in {0.1, 0.3, 1, 3, 10}, n in {100, 200, 500, 1000, 2000}. 10 replicates per cell.

| Row | Script | Launcher |
|---|---|---|
| Gibbs | `private_mean_coupling_unknown_variance.r` | `create_job_private_mean_coupling_unknown_variance.sh` |
| Stan (centered and non-centered) | `private_mean_hmc_unknown_variance.r` with `gaussian_mean_unknown_variance_two_moments_{centered,noncentered}.stan` | `create_job_private_mean_hmc_unknown_variance.sh` |
| Gibbs (non-centered) | `private_mean_coupling_unknown_variance_noncentered.r` | `create_job_private_mean_coupling_unknown_variance_noncentered.sh` |

> **Important:** the centered Gibbs and Stan launchers default to the *classic* Gaussian mechanism. The figure uses the **analytic** calibration, so run those launchers with `CALIBRATION=analytic`. The non-centered Gibbs launcher already defaults to analytic, with 5 MH steps for each of theta and log sigma^2.

```bash
CALIBRATION=analytic bash create_job_private_mean_coupling_unknown_variance.sh
CALIBRATION=analytic bash create_job_private_mean_hmc_unknown_variance.sh
bash create_job_private_mean_coupling_unknown_variance_noncentered.sh
# then:
python plot_unknown_variance_combined_heatmaps.py analytic compact
```

The plotting script reads the `*_replicates.csv` files in the three `results_unknown_variance_two_moments*` directories directly; this experiment has no extract step. The `compact` option leaves out n=200 and epsilon in {0.3, 3}.

## 2. Hierarchical linear regression

Grid: epsilon in {0.1, 0.3, 1, 3, 10}, n in {100, 200, 500, 1000, 2000}, true sigma^2 in {0.01, 0.1, 1, 10}, C = 1. 10 chains per cell.

| Row | Script |
|---|---|
| Gibbs | `private_gibbs_linreg_hierarch_analytic.r` |
| Stan (centered) | `private_hmc_linreg_stan_hierarch_analytic.r` with `linreg_private_hierarch.stan` |
| Stan (non-centered) | `private_hmc_linreg_stan_hierarch_noncentered_analytic.R` with `linreg_private_hierarch_noncentered.stan` |

```bash
bash create_job_linreg_hierarch_analytic.sh gibbs
bash create_job_linreg_hierarch_analytic.sh hmc
bash create_job_linreg_hierarch_analytic.sh hmc_nc
# writes results_analytic_gaussian/*.rdata, then:
Rscript extract_hierarch_analytic_results.r      # -> hierarch_analytic_results.csv
python plot_hierarch_analytic_heatmaps.py
```

Direct call: `Rscript <script> <epsilon> <n> <C> <true_sigma_sq> <n_chains>`.
The launcher's `gibbs_nc` option points to a script that is not part of this repository, because the figure does not use it.

Each cell in the figure is the **median** across chains of per-chain ESS/runtime.

## 3. Logistic regression (replace-one calibration)

Grid: s0^2 in {0.1, 0.5, 1, 2, 5}, epsilon in {0.1, 0.3, 1, 3, 10}, n in {100, 200, 500, 1000, 2000}. 10 replicates per cell.

| Row | Script | Launcher |
|---|---|---|
| Gibbs | `private_gibbs_logreg_replace_one.r` | `create_job_gibbs_logreg_replace_one.sh` |
| Stan | `private_hmc_logreg_replace_one.r` with `logreg_objective_perturb_full_intercept_betaX_moments.stan` | `create_job_hmc_logreg_replace_one.sh` |
| Stan (non-centered) | `private_hmc_logreg_objective_perturb_noncentered_replace_one.r` with `logreg_objective_perturb_full_intercept_betaX_privateMomK9010_noncentered.stan` | `create_job_hmc_logreg_noncentered_replace_one.sh` |

```bash
bash create_job_gibbs_logreg_replace_one.sh
bash create_job_hmc_logreg_replace_one.sh
bash create_job_hmc_logreg_noncentered_replace_one.sh
# writes results_replace_one/, then:
Rscript extract_logreg_replace_one_ess.r         # -> logreg_replace_one_ess.csv
python plot_logreg_replace_one_heatmaps.py no200
```

Direct calls:
- Gibbs: `Rscript private_gibbs_logreg_replace_one.r <s0_sq> <epsilon> <n> <n_reps> <n_beta_proposals> <step_beta> <step_m> <step_log_kappa>`. The figure used `100 0.3 0.15 0.10` for the last four arguments.
- HMC: `Rscript <script> <s0_sq> <epsilon> <n> <n_reps>`

The `no200` option leaves out the n=200 column.

## Included data

These files hold the summary results behind the three figures. With them, the plotting commands above redraw the figures exactly:

- `results_unknown_variance_two_moments*/…_fixed_analytic*_replicates.csv`: per-replicate ESS and runtime, figure 1
- `hierarch_analytic_results.csv`: figure 2
- `logreg_replace_one_ess.csv`: figure 3

The raw MCMC output (`.rdata`/`.rds`) is not included because it is too large. Rerun the simulations to regenerate it.

Plots are written to `plots/`. The reference versions are in `figures/`.
