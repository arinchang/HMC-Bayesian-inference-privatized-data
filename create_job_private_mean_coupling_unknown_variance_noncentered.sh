#!/bin/bash
# Non-centered Metropolis-within-Gibbs (private_mean_coupling_unknown_variance_noncentered.r),
# same grid/settings as the centered Gibbs sweep. MH tuning args 13-16 left at
# script defaults (step_theta=0.5, step_log_sigma2=0.3, 5 MH steps each).

# Configuration
SCRIPT_NAME="private_mean_coupling_unknown_variance_noncentered.r"
WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repo root by default
OUTPUT_DIR="${WORK_DIR}/job_outputs"
RESULTS_DIR="${WORK_DIR}/results_unknown_variance_two_moments_noncentered"
JOB_PREFIX="private_mean_coupling_unknown_variance_noncentered"
C=1.0

# Defaults of the R script, spelled out because calibration is positional arg 12.
# cores=10 matches what cores=auto resolved to (min(10, detected-1)) on compute nodes.
N_REPS=10
IG_SHAPE=3
N_ITER=5000
BURN_IN=1000
SEED=2026
CORES=10
TRUTH_MODE="fixed"
# Override with: CALIBRATION=classic bash create_job_private_mean_coupling_unknown_variance_noncentered.sh
CALIBRATION="${CALIBRATION:-analytic}"   # script default; classic rejects epsilon>1

# MH steps per iteration for theta (mu) and log(sigma2) (script args 15, 16).
# Step sizes (args 13, 14) stay at the script defaults; they are tuned in burn-in.
#   MH_STEPS=20 TIME=2:00:00 bash create_job_private_mean_coupling_unknown_variance_noncentered.sh
STEP_THETA=0.5
STEP_LOG_SIGMA2=0.3
MH_STEPS_THETA="${MH_STEPS_THETA:-${MH_STEPS:-5}}"
MH_STEPS_LOG_SIGMA2="${MH_STEPS_LOG_SIGMA2:-${MH_STEPS:-5}}"

# SLURM parameters
ACCOUNT="${ACCOUNT:-your_slurm_account}"   # set to your SLURM account
TIME="${TIME:-4:00:00}"
PARTITION="cpu"

# Parameter arrays
ratio_values=(0.001 0.01 0.1 1 10)
epsilons=(0.1 0.3 1.0 3.0 10)
n_values=(100 200 500 1000 2000)

cd "$WORK_DIR" || exit 1
mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR"

# Function to create and submit job
submit_job() {
    local ratio_value=$1
    local epsilon=$2
    local n=$3

    # Matches the R script's output name (format(x, scientific=FALSE) drops trailing zeros)
    local result_file="${RESULTS_DIR}/private_two_moments_hierarchical_ratio$(Rfmt "$ratio_value")_eps$(Rfmt "$epsilon")_n${n}_C$(Rfmt "$C")_a${IG_SHAPE}_${TRUTH_MODE}_${CALIBRATION}_noncentered_mhTheta${MH_STEPS_THETA}_mhLogSigma2${MH_STEPS_LOG_SIGMA2}.rdata"
    if [ -f "$result_file" ]; then
        echo "Skipping (result exists): $result_file"
        return
    fi

    local job_name="${JOB_PREFIX}_ratio-${ratio_value}_ep-${epsilon}_n-${n}"
    # tag non-default calibrations so logs don't collide
    [ "$CALIBRATION" != "analytic" ] && job_name="${job_name}_${CALIBRATION}"
    # tag non-default MH step counts (5/5 keeps the original names)
    if [ "$MH_STEPS_THETA" != "5" ] || [ "$MH_STEPS_LOG_SIGMA2" != "5" ]; then
        job_name="${job_name}_mh${MH_STEPS_THETA}-${MH_STEPS_LOG_SIGMA2}"
    fi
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
#SBATCH --cpus-per-task=10
#SBATCH --qos=standby

# coda/foreach/doParallel are were installed under R 4.2 on the original cluster; adjust module/library to your system
module load r/4.2.2
# export R_LIBS_USER=/path/to/your/R/library   # if packages live in a user library

cd ${WORK_DIR}

# Run the R script: ratio epsilon n C
ARGS="${ratio_value} ${epsilon} ${n} ${C} ${N_REPS} ${IG_SHAPE} ${N_ITER} ${BURN_IN} ${SEED} ${CORES} ${TRUTH_MODE} ${CALIBRATION} ${STEP_THETA} ${STEP_LOG_SIGMA2} ${MH_STEPS_THETA} ${MH_STEPS_LOG_SIGMA2}"
echo "Running: Rscript ${SCRIPT_NAME} \$ARGS"
Rscript ${SCRIPT_NAME} \$ARGS

echo "Job completed at: \$(date)"
EOF

    echo "Submitting job: $job_name"
    sbatch "$slurm_file"
}

# Mimic R's format(x, scientific=FALSE) for these values: 1.0 -> 1, 0.10 -> 0.1
Rfmt() {
    awk -v x="$1" 'BEGIN { s = sprintf("%.10f", x); sub(/0+$/, "", s); sub(/\.$/, "", s); print s }'
}

# Main loop - submit all combinations
echo "Starting job submissions..."
job_count=0

for ratio_value in "${ratio_values[@]}"; do
    for epsilon in "${epsilons[@]}"; do
        for n in "${n_values[@]}"; do
            submit_job "$ratio_value" "$epsilon" "$n"
            ((job_count++))
            sleep 0.1
        done
    done
done

echo "Processed $job_count combinations."
echo "Monitor jobs with: squeue -u \$USER"
