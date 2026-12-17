# Chinmay — first-day replication and code review (2026-12-17)

## Scope and project objective

This first pass follows Arin's requested direction: understand the data-augmentation MCMC code, use the analytic Gaussian mechanism rather than the classical calibration outside its usual epsilon range, exercise the full-data Stan/HMC implementation, and compare computational efficiency using effective sample size per second (ESS/sec).

The repository studies Bayesian inference from privatized summaries. Instead of replacing the likelihood of the private release with a CLT/Gaussian synthetic likelihood approximation, the main samplers augment the posterior with the latent, unclipped observations. Conditional on those observations, the model parameters often retain simple updates; the privacy mechanism enters through the likelihood of the released clipped moments. Stan samples the same augmented posterior with HMC/NUTS.

Three supplied experiment families were reviewed:

1. **Gaussian mean with unknown variance.** Releases the clipped empirical mean and clipped empirical second moment through one joint Gaussian mechanism. The joint replacement sensitivity is `sqrt(4*C^2 + C^4) / n`. This is the cleanest centered/non-centered test bed and is the model used for the fresh runs below.
2. **Hierarchical linear regression.** Compares Gibbs, centered Stan, and non-centered Stan under the analytic Gaussian mechanism; the reported heatmap cells are medians of per-chain ESS/runtime.
3. **Logistic regression.** Uses objective perturbation plus private moments with replace-one calibration, then compares Gibbs and centered/non-centered HMC.

The shell launchers enumerate the full parameter grids as SLURM jobs. They are cluster-specific (Purdue account, partition, QOS, and R module assumptions), so local testing used the R entry points directly.

## Environment installed

A self-contained conda-forge environment was created because no working local R installation was present and the existing Homebrew prefix would have required building a large R toolchain from source.

- R 4.4.3
- CmdStanR 0.9.0
- CmdStan 2.40.0
- `coda`, `foreach`, `doParallel`, and `posterior`
- Python 3.12 with NumPy 2.5.5, pandas 3.1.2, and Matplotlib 3.11.2

The minimal environment specification is in [`environment.yml`](environment.yml). CmdStan was exposed to CmdStanR with the `CMDSTAN` environment variable.

## Commands run

All commands below were run from the repository root. `Rscript` and `python` refer to the binaries in the isolated environment.

### Reproduce the supplied heatmaps from committed summary data

```bash
python plot_unknown_variance_combined_heatmaps.py analytic compact
python plot_hierarch_analytic_heatmaps.py
python plot_logreg_replace_one_heatmaps.py no200
```

All three pipelines completed. They generated 16 plots in total: four unknown-variance panels, eight hierarchical-regression panels, and four logistic-regression panels. Representative ESS/sec figures are in [`reproduced-figures/`](reproduced-figures/). Their dimensions differ from the committed reference PNGs by only 0–2 pixels because the local Matplotlib/font stack is newer; the scripts loaded the full committed summaries (500 unknown-variance configurations and 750 logistic-regression entries) without missing-method errors.

### Fresh analytic-Gaussian Gibbs runs

```bash
Rscript private_mean_coupling_unknown_variance.r 0.1 0.1 100 1 3 3 1200 300 2026 3 fixed analytic
Rscript private_mean_coupling_unknown_variance.r 0.1 1   100 1 3 3 1200 300 2026 3 fixed analytic
Rscript private_mean_coupling_unknown_variance.r 0.1 10  100 1 3 3 1200 300 2026 3 fixed analytic
Rscript private_mean_coupling_unknown_variance_noncentered.r 0.1 1 100 1 3 3 1200 300 2026 3 fixed analytic 0.15 0.10 5 5
```

These use identical seeds and model settings across methods: `ratio=0.1`, `n=100`, `C=1`, inverse-gamma shape 3, fixed truth, 1,200 iterations with 300 burn-in, and three replicates. The non-centered Gibbs run performs five MH proposals each for theta and log variance per sweep.

### Fresh centered and non-centered Stan runs

```bash
Rscript private_mean_hmc_unknown_variance.r 0.1 1 100 1 1 3 600 300 2026 2 fixed analytic centered    0.95 12
Rscript private_mean_hmc_unknown_variance.r 0.1 1 100 1 1 3 600 300 2026 2 fixed analytic noncentered 0.95 12
```

Each is a deliberately short two-chain smoke test using the same simulated private release, 300 warmup and 300 sampling iterations per chain, `adapt_delta=0.95`, and maximum treedepth 12. Compilation time is excluded by the scripts; reported runtime is sampling time.

## Fresh results

The machine-readable aggregate is [`fresh-runs/summary.csv`](fresh-runs/summary.csv), the per-replicate outputs are in [`fresh-runs/csv/`](fresh-runs/csv/), and trace/ACF/posterior diagnostic PDFs are in [`fresh-runs/diagnostics/`](fresh-runs/diagnostics/).

| Method | epsilon | theta ESS/sec | variance ESS/sec | Key diagnostic |
|---|---:|---:|---:|---|
| Gibbs centered | 0.1 | 4.87 | 20.97 | latent-x acceptance 0.996 |
| Gibbs centered | 1 | 24.37 | 30.56 | latent-x acceptance 0.990 |
| Gibbs centered | 10 | 208.63 | 90.36 | latent-x acceptance 0.921 |
| Gibbs non-centered | 1 | 465.22 | 400.36 | latent-z acceptance 0.991 |
| Stan centered | 1 | 10.38 | 34.45 | low E-BFMI in 2/2 chains; R-hat 1.189 / 1.102 |
| Stan non-centered | 1 | 946.93 | 1931.35 | 0 divergences; 0 treedepth hits; R-hat 1.001 / 0.999 |

### Interpretation

- The analytic Gaussian standard deviation fell from `0.5480` at epsilon 0.1 to `0.07123` at epsilon 1 and `0.01018` at epsilon 10. As privacy noise decreased, centered Gibbs theta ESS/sec increased from 4.87 to 208.63. This is the expected geometry: a highly noisy release leaves a broad, strongly coupled augmented posterior and slow movement in theta.
- At epsilon 1, the non-centered transformations were materially better in this small test. Non-centered Gibbs increased theta ESS/sec by about 19x relative to centered Gibbs. Non-centered Stan increased theta ESS/sec by about 91x relative to centered Stan and eliminated the centered run's energy warning.
- The centered Stan run should be treated as a failed diagnostic smoke test, not a competitive benchmark: R-hat values above 1.1 and low E-BFMI show that 300 post-warmup draws were insufficient for that geometry even though there were no divergences.
- The non-centered Stan run passed the basic short-run diagnostics and is the most promising path for a larger local or cluster sweep. Its ESS can exceed the nominal post-warmup draw count because antithetic autocorrelation is possible; the important comparison still requires longer runs and multiple independent data replicates.
- Coverage values from one or three replicates are included only to verify the code path. They are not statistically interpretable as coverage estimates.

## Code-level understanding and checks

- The Gibbs sampler alternates conjugate updates for theta and variance with independence-MH updates of each latent observation. Proposals come from the observation model, so those proposal/prior-predictive terms cancel and the MH ratio depends only on the joint private-release likelihood.
- The code maintains clipped first- and second-moment sums, making each latent-coordinate proposal O(1) rather than recomputing both statistics from all observations.
- Analytic Gaussian calibration solves the exact privacy-loss equation numerically. This is required for the requested epsilon grid because the familiar classical sufficient calibration is normally stated for `0 < epsilon <= 1`.
- The Stan implementation targets the full augmented posterior rather than a CLT approximation. Centered and non-centered programs differ in whether the latent observations or standard-normal latent variables are the parameters.
- Both Stan models report divergences, treedepth saturation, acceptance statistics, R-hat, and coda ESS. With multiple chains, the helper sums per-chain ESS rather than concatenating chains as if they were one stationary trajectory.
- The plotting scripts consistently use the requested analytic-calibration filename tags, preventing accidental mixing of classic and analytic Gaussian outputs.

## Recommended next steps

1. Expand the epsilon-1 centered/non-centered comparison to at least four chains and several thousand post-warmup draws, then require R-hat below 1.01, acceptable E-BFMI, zero divergences, and stable bulk/tail ESS before comparing speed.
2. Run 10 independent replicates at epsilon in `{0.1, 0.3, 1, 3, 10}` for `n=100` first. This isolates the privacy trend before expanding the ratio and sample-size axes.
3. Repeat the comparison at `ratio` in `{0.001, 0.01, 0.1, 1, 10}` to map the centered/non-centered crossover as prior variance changes.
4. Preserve compilation-excluded sampling time for method comparisons, but separately record end-to-end wall time and peak memory for practical reproducibility.
5. Move the validated sweep to SLURM only after adapting account/partition/QOS/module lines; keep exact package versions and seeds with every batch.

## Limitations of this first-day report

This is a reproducibility and diagnostic pass, not a completed scientific replication. The fresh runs intentionally use small replicate counts and short chains. Any large ESS/sec ratios may change with longer chains, different hardware, or broader grid cells. The evidence is strong enough to prioritize non-centering and to flag the centered Stan geometry, but not to make a publication-level performance claim.
