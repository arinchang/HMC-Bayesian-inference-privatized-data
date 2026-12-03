#!/bin/bash
# =============================================================================
# Submit checkpoint-aware SLURM jobs for the hierarchical linear regression
# experiments with ANALYTIC Gaussian-mechanism calibration (Balle & Wang 2018):
#   gibbs: private_gibbs_linreg_hierarch_analytic.r
#   hmc:   private_hmc_linreg_stan_hierarch_analytic.r
#   hmc_nc: private_hmc_linreg_stan_hierarch_noncentered_analytic.R
#   gibbs_nc: private_gibbs_linreg_hierarch_noncentered_analytic.R (nprop=100)
#
# Grid (same as the other linreg hierarch sweeps):
#   epsilon  in {0.1, 0.3, 1.0, 3.0, 10.0}
#   n        in {100, 200, 500, 1000, 2000}
#   sigma_sq in {10, 1, 0.1, 0.01},  C = 1.0,  10 chains
#
# Small n -> qos=standby 4h; large n -> qos=normal 24h.
# The R scripts checkpoint after each chain. SLURM sends SIGUSR1 10 minutes
# before the time limit; the job resubmits itself only if the checkpoint was
# updated during this window (crashes / zero-progress windows never loop).
# Jobs exit immediately if the final result already exists.
#
# Results: results_analytic_gaussian/{gibbs,hmc}_linreg_hierarch_eps*_n*_C*_sigma_sq*.rdata
#          (results_analytic_gaussian may be a symlink to scratch storage)
#
# Results (hmc_nc): results_analytic_gaussian/hmc_linreg_hierarch_noncentered_eps*_....rdata
#
# Results (gibbs_nc): results_analytic_gaussian/gibbs_linreg_hierarch_noncentered_multiprop_nprop100_eps*_....rdata
#
# Usage: ./create_job_linreg_hierarch_analytic.sh [gibbs|hmc|hmc_nc|gibbs_nc|both]   (default both = gibbs+hmc)
#        ONLY_N="2000" ./create_job_linreg_hierarch_analytic.sh hmc
# =============================================================================

WHICH="${1:-both}"
ONLY_N="${ONLY_N:-}"
NO_SUBMIT="${NO_SUBMIT:-}"   # 1 = write job scripts only
NPROP="${NPROP:-100}"        # gibbs_nc: MH proposals per global block (script arg 6)

WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repo root by default
OUTPUT_DIR="${WORK_DIR}/job_outputs"
SCRIPTS_DIR="${WORK_DIR}/slurm_scripts_linreg_hierarch_analytic"
RESULTS_DIR="${WORK_DIR}/results_analytic_gaussian"
ACCOUNT="${ACCOUNT:-your_slurm_account}"   # set to your SLURM account
PARTITION="cpu"

epsilons=(0.1 0.3 1.0 3.0 10.0)
n_values=(100 200 500 1000 2000)
sigma_sq_vals=(10 1 0.1 0.01)
C=1.0
N_CHAINS=10

mkdir -p "$OUTPUT_DIR" "$SCRIPTS_DIR" "$RESULTS_DIR"

submit_job() {
  local method=$1 epsilon=$2 n=$3 sigma_sq=$4
  local script_name prefix large_n_min mem_line="" cpus=1
  if [ "$method" = "gibbs" ]; then
    script_name="private_gibbs_linreg_hierarch_analytic.r"
    prefix="gibbs_hier_ag"
    large_n_min=1000
  elif [ "$method" = "gibbs_nc" ]; then
    script_name="private_gibbs_linreg_hierarch_noncentered_analytic.R"
    prefix="gibbsnc_hier_ag"
    [ "$NPROP" != "100" ] && prefix="gibbsnc${NPROP}_hier_ag"
    large_n_min="${GIBBS_NC_LARGE_N_MIN:-1000}"
    # chains run in parallel (one CPU each); see run_study() in the R script
    cpus=10; mem_line="#SBATCH --mem=20000M"
  elif [ "$method" = "hmc_nc" ]; then
    script_name="private_hmc_linreg_stan_hierarch_noncentered_analytic.R"
    prefix="hmcnc_hier_ag"
    large_n_min=1000
    [ "$n" -ge 1000 ] && mem_line="#SBATCH --mem=4000M"
  else
    script_name="private_hmc_linreg_stan_hierarch_analytic.r"
    prefix="hmc_hier_ag"
    large_n_min=500
    [ "$n" -ge 1000 ] && mem_line="#SBATCH --mem=4000M"
  fi

  local extra_args=""
  [ "$method" = "gibbs_nc" ] && extra_args="${NPROP}"
  local qos="standby" time_limit="4:00:00"
  if [ "$n" -ge "$large_n_min" ]; then qos="normal"; time_limit="24:00:00"; fi
  # gibbs_nc: always normal QOS; one n=2000 chain takes ~23h, so give it 3 days
  if [ "$method" = "gibbs_nc" ]; then
    qos="normal"; time_limit="24:00:00"
    [ "$n" -ge 2000 ] && [ "$NPROP" -ge 50 ] && time_limit="3-00:00:00"
  fi

  local job_name="${prefix}_ep-${epsilon}_n-${n}_sigma_sq-${sigma_sq}"
  local stem_method="$method"
  [ "$method" = "hmc_nc" ] && stem_method="hmc"
  local stem_tag=""
  [ "$method" = "hmc_nc" ] && stem_tag="noncentered_"
  if [ "$method" = "gibbs_nc" ]; then stem_method="gibbs"; stem_tag="noncentered_multiprop_nprop${NPROP}_"; fi
  local stem="${RESULTS_DIR}/${stem_method}_linreg_hierarch_${stem_tag}eps${epsilon}_n${n}_C${C}_sigma_sq${sigma_sq}"
  local result_file="${stem}.rdata"
  local ckpt_file="${stem}_ckpt.rdata"
  local slurm_file="${SCRIPTS_DIR}/${job_name}.sh"

  [ -f "$result_file" ] && { echo "  done already: $job_name"; return; }

  cat > "$slurm_file" << EOF
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --output=${OUTPUT_DIR}/${job_name}.out
#SBATCH --error=${OUTPUT_DIR}/${job_name}.err
#SBATCH --open-mode=append
#SBATCH --account=${ACCOUNT}
#SBATCH --time=${time_limit}
#SBATCH --partition=${PARTITION}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${cpus}
${mem_line}
#SBATCH --qos=${qos}
#SBATCH --signal=B:USR1@600

RESULT_FILE="${result_file}"
CKPT_FILE="${ckpt_file}"
SELF_SCRIPT="${slurm_file}"

if [ -f "\${RESULT_FILE}" ]; then
  echo "Already complete: \${RESULT_FILE}"
  exit 0
fi

START_MARKER=\$(mktemp)

handle_timeout() {
  echo "=== Time limit approaching at \$(date) ==="
  kill \$RPID 2>/dev/null
  # progress = checkpoint or any per-chain file (gibbs_nc) written this window
  if [ -f "\${CKPT_FILE}" ] && [ "\${CKPT_FILE}" -nt "\${START_MARKER}" ] || \
     [ -n "\$(find "\$(dirname "\${CKPT_FILE}")/" -maxdepth 1 -name "\$(basename "\${CKPT_FILE}" _ckpt.rdata)_chain*.rds" -newer "\${START_MARKER}" 2>/dev/null | head -1)" ]; then
    echo "Checkpoint progressed this window, resubmitting \${SELF_SCRIPT}"
    sbatch "\${SELF_SCRIPT}"
  else
    echo "No new checkpoint this window; NOT resubmitting."
  fi
  exit 0
}
trap handle_timeout USR1

module load r/4.4
# export R_LIBS_USER=/path/to/your/R/library   # if packages live in a user library
cd ${WORK_DIR}

echo "=== Job \${SLURM_JOB_ID} ${job_name} (qos=${qos}) started at \$(date) ==="
Rscript ${script_name} ${epsilon} ${n} ${C} ${sigma_sq} ${N_CHAINS} ${extra_args} &
RPID=\$!
wait \$RPID
echo "=== Rscript exited with status \$? at \$(date) ==="

if [ -f "\${RESULT_FILE}" ]; then
  echo "Result complete."
else
  echo "Rscript ended without a result; NOT resubmitting."
fi
EOF
  chmod +x "$slurm_file"
  if [ -n "$NO_SUBMIT" ]; then echo "  Wrote: $job_name"; ((job_count++)); return; fi
  sbatch "$slurm_file" >/dev/null && echo "  Submitted: $job_name (qos=${qos}, time=${time_limit})"
  ((job_count++))
  sleep 0.05
}

job_count=0
methods=()
case "$WHICH" in
  gibbs) methods=(gibbs) ;;
  hmc)   methods=(hmc) ;;
  hmc_nc) methods=(hmc_nc) ;;
  gibbs_nc) methods=(gibbs_nc) ;;
  both)  methods=(gibbs hmc) ;;
  *) echo "Usage: $0 [gibbs|hmc|hmc_nc|gibbs_nc|both]"; exit 1 ;;
esac

for method in "${methods[@]}"; do
  for epsilon in "${epsilons[@]}"; do
    for n in "${n_values[@]}"; do
      if [ -n "$ONLY_N" ] && [[ " $ONLY_N " != *" $n "* ]]; then continue; fi
      for sigma_sq in "${sigma_sq_vals[@]}"; do
        submit_job "$method" "$epsilon" "$n" "$sigma_sq"
      done
    done
  done
done

echo ""
echo "Submitted ${job_count} jobs.  Scripts in ${SCRIPTS_DIR}"
