#!/bin/bash

# Configuration
SCRIPT_NAME="private_mean_hmc_unknown_variance.r"
WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repo root by default
OUTPUT_DIR="${WORK_DIR}/job_outputs"
RESULTS_DIR="${WORK_DIR}/results_unknown_variance_two_moments_stan"
JOB_PREFIX="private_mean_hmc_unknown_variance"
TMP_ROOT="${TMP_ROOT:-${TMPDIR:-/tmp}/slurm_tmp_$USER}"
C=1.0

# Same defaults as the Gibbs sweep (create_job_private_mean_coupling_unknown_variance.sh),
# spelled out because parameterization is positional arg 13.
N_REPS=10
IG_SHAPE=3
N_ITER=5000
BURN_IN=1000
SEED=2026
N_CHAINS=1
TRUTH_MODE="fixed"
# Override with: CALIBRATION=analytic ./create_job_private_mean_hmc_unknown_variance.sh
CALIBRATION="${CALIBRATION:-classic}"

# SLURM parameters
ACCOUNT="${ACCOUNT:-your_slurm_account}"   # set to your SLURM account
TIME="4:00:00"
PARTITION="cpu"

# Parameter arrays (same grid as the Gibbs sweep)
parameterizations=(centered noncentered)
ratio_values=(0.001 0.01 0.1 1 10)
epsilons=(0.1 0.3 1.0 3.0 10)
n_values=(100 200 500 1000 2000)

cd "$WORK_DIR" || exit 1
mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR" "$TMP_ROOT"

# Mimic R's format(x, scientific=FALSE) for these values: 1.0 -> 1, 0.10 -> 0.1
Rfmt() {
    awk -v x="$1" 'BEGIN { s = sprintf("%.10f", x); sub(/0+$/, "", s); sub(/\.$/, "", s); print s }'
}

# Function to create and submit job
submit_job() {
    local param=$1
    local ratio_value=$2
    local epsilon=$3
    local n=$4

    # Matches the R script's output name
    local result_file="${RESULTS_DIR}/stan_${param}_ratio$(Rfmt "$ratio_value")_eps$(Rfmt "$epsilon")_n${n}_C$(Rfmt "$C")_a${IG_SHAPE}_${TRUTH_MODE}_${CALIBRATION}.rdata"
    if [ -f "$result_file" ]; then
        echo "Skipping (result exists): $result_file"
        return
    fi

    local job_name="${JOB_PREFIX}_${param}_ratio-${ratio_value}_ep-${epsilon}_n-${n}"
    # keep the original (classic) names; tag other calibrations so logs don't collide
    [ "$CALIBRATION" != "classic" ] && job_name="${job_name}_${CALIBRATION}"
    local output_file="${OUTPUT_DIR}/${job_name}.out"
    local error_file="${OUTPUT_DIR}/${job_name}.err"
    local slurm_file="${job_name}.slurmjob"

    # Create SLURM job file
    cat > "$slurm_file" << EOF
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --output=${output_file}
#SBATCH --error=${error_file}
#SBATCH --account=${ACCOUNT}
#SBATCH --time=${TIME}
#SBATCH --partition=${PARTITION}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --qos=standby

# rstan is not installed on Negishi; cmdstanr lives in the R 4.2 user library
module load r/4.2.2
# export R_LIBS_USER=/path/to/your/R/library   # if packages live in a user library

# CmdStan CSVs (all n latent draws) go to a per-job temp dir
export TMPDIR=${TMP_ROOT}/\${SLURM_JOB_ID}
mkdir -p \$TMPDIR
trap "rm -rf \$TMPDIR" EXIT

cd ${WORK_DIR}

ARGS="${ratio_value} ${epsilon} ${n} ${C} ${N_REPS} ${IG_SHAPE} ${N_ITER} ${BURN_IN} ${SEED} ${N_CHAINS} ${TRUTH_MODE} ${CALIBRATION} ${param}"
echo "Running: Rscript ${SCRIPT_NAME} \$ARGS"
Rscript ${SCRIPT_NAME} \$ARGS

echo "Job completed at: \$(date)"
EOF

    echo "Submitting job: $job_name"
    sbatch "$slurm_file"
}

# Main loop - submit all combinations
echo "Starting job submissions..."
job_count=0

for param in "${parameterizations[@]}"; do
    for ratio_value in "${ratio_values[@]}"; do
        for epsilon in "${epsilons[@]}"; do
            for n in "${n_values[@]}"; do
                submit_job "$param" "$ratio_value" "$epsilon" "$n"
                ((job_count++))
                sleep 0.1
            done
        done
    done
done

echo "Processed $job_count combinations."
echo "Monitor jobs with: squeue -u \$USER"
