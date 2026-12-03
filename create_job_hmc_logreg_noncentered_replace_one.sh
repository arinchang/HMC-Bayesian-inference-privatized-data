#!/bin/bash
# =============================================================================
# Submit checkpoint-aware SLURM jobs for the HMC objective-perturbation
# intercept logistic regression experiment with hierarchical Beta covariate,
# private K-norm moment release, NON-CENTERED parameterization, with
# fixed-size REPLACE-ONE calibration
# (private_hmc_logreg_objective_perturb_noncentered_replace_one.r).
#
# Varied: s0_sq   in {0.1, 0.5, 1.0, 2.0, 5.0}
#         epsilon in {0.1, 0.3, 1.0, 3.0, 10.0}
#         n       in {100, 200, 500, 1000, 2000}
#
# Small n (100, 200, 500) -> qos=standby, 4h windows
# Large n (1000, 2000)    -> qos=normal, 24h windows
#
# The R script checkpoints after each rep. SLURM sends SIGUSR1 10 minutes
# before the time limit; the job then resubmits itself, but only if it saved
# a new rep checkpoint during this window (so crashes / zero-progress windows
# never loop). Jobs exit immediately if the final result already exists.
#
# Result files:
#   results_replace_one/hmc_logreg_objperturb_full_intercept_betaX_
#     privateMomK9010_noncentered_s0sq<S>_eps<E>_n<N>_p1_q2.rds
# =============================================================================

SCRIPT_NAME="private_hmc_logreg_objective_perturb_noncentered_replace_one.r"
WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repo root by default
SCRIPTS_DIR="${WORK_DIR}/slurm_scripts_hmc_logreg_noncentered_replace_one"
OUTPUT_DIR="${WORK_DIR}/job_outputs"

ACCOUNT="${ACCOUNT:-your_slurm_account}"   # set to your SLURM account
PARTITION="cpu"

SMALL_N_QOS="standby"
SMALL_N_TIME="4:00:00"
LARGE_N_QOS="normal"
LARGE_N_TIME="24:00:00"
LARGE_N_MIN=1000

# n=2000 reps need ~8+ GB (OOM at the 4-CPU default of 7.5 GB); MaxMemPerCPU ~2 GB
BIG_N_MIN=2000
BIG_N_CPUS=8
BIG_N_MEM="16000M"

# Optional: only submit these n values, e.g.  ONLY_N="2000" ./create_job_...sh
ONLY_N="${ONLY_N:-}"

N_REPS=10
P=1
Q=2

s0_sq_values=(0.1 0.5 1.0 2.0 5.0)
epsilons=(0.1 0.3 1.0 3.0 10.0)
n_values=(100 200 500 1000 2000)

mkdir -p "$SCRIPTS_DIR" "$OUTPUT_DIR"

write_and_submit() {
    local s0_sq=$1
    local epsilon=$2
    local n=$3

    local qos=$SMALL_N_QOS
    local time_limit=$SMALL_N_TIME
    if [ "$n" -ge "$LARGE_N_MIN" ]; then
        qos=$LARGE_N_QOS
        time_limit=$LARGE_N_TIME
    fi
    local cpus=4
    local mem_line=""
    if [ "$n" -ge "$BIG_N_MIN" ]; then
        cpus=$BIG_N_CPUS
        mem_line="#SBATCH --mem=${BIG_N_MEM}"
    fi

    local s0sq_fmt=$(printf "%.2f" "$s0_sq")
    local eps_fmt=$(printf  "%.2f" "$epsilon")

    local job_name="hmc_r1nc_s0sq${s0_sq}_ep${epsilon}_n${n}"
    local result_stem="${WORK_DIR}/results_replace_one/hmc_logreg_objperturb_full_intercept_betaX_privateMomK9010_noncentered_s0sq${s0sq_fmt}_eps${eps_fmt}_n${n}_p${P}_q${Q}"
    local result_file="${result_stem}.rds"
    local script_file="${SCRIPTS_DIR}/${job_name}.sh"
    local output_file="${OUTPUT_DIR}/${job_name}.out"
    local error_file="${OUTPUT_DIR}/${job_name}.err"

    cat > "$script_file" << SLURM
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --output=${output_file}
#SBATCH --error=${error_file}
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
RESULT_STEM="${result_stem}"
SELF_SCRIPT="${script_file}"

# Skip if already complete
if [ -f "\${RESULT_FILE}" ]; then
    echo "Already complete: \${RESULT_FILE}"
    exit 0
fi

START_MARKER=\$(mktemp)

# Near the time limit: resubmit only if a rep checkpoint was written this window.
handle_timeout() {
    echo "=== Time limit approaching at \$(date) ==="
    pkill -P \$\$ Rscript 2>/dev/null
    if [ -n "\$(find "\$(dirname "\${RESULT_STEM}")/" -maxdepth 1 -name "\$(basename "\${RESULT_STEM}")_rep*_ckpt.rdata" -newer "\${START_MARKER}" 2>/dev/null)" ]; then
        echo "Rep checkpoint progressed this window — resubmitting \${SELF_SCRIPT}"
        sbatch "\${SELF_SCRIPT}"
    else
        echo "No new rep checkpoint this window; NOT resubmitting."
    fi
    exit 0
}
trap handle_timeout USR1

module load r/4.4
# export R_LIBS_USER=/path/to/your/R/library   # if packages live in a user library
cd ${WORK_DIR}

echo "=== Job \${SLURM_JOB_ID} ${job_name} (qos=${qos}) started at \$(date) ==="
echo "Running: Rscript ${SCRIPT_NAME} ${s0_sq} ${epsilon} ${n} ${N_REPS}"
Rscript ${SCRIPT_NAME} ${s0_sq} ${epsilon} ${n} ${N_REPS} &
wait \$!
echo "Rscript exited with status \$? at \$(date)"

if [ -f "\${RESULT_FILE}" ]; then
    echo "Result complete."
else
    echo "Rscript ended without a result; NOT resubmitting."
fi
SLURM

    chmod +x "$script_file"
    echo "Submitting: $job_name (qos=${qos}, time=${time_limit})"
    sbatch "$script_file"
}

echo "Submitting HMC NON-CENTERED logreg REPLACE-ONE jobs (p=${P}, q=${Q}, n_reps=${N_REPS})..."
job_count=0

for s0_sq in "${s0_sq_values[@]}"; do
    for epsilon in "${epsilons[@]}"; do
        for n in "${n_values[@]}"; do
            if [ -n "$ONLY_N" ] && [[ " $ONLY_N " != *" $n "* ]]; then continue; fi
            if [ -f "${WORK_DIR}/results_replace_one/hmc_logreg_objperturb_full_intercept_betaX_privateMomK9010_noncentered_s0sq$(printf %.2f $s0_sq)_eps$(printf %.2f $epsilon)_n${n}_p${P}_q${Q}.rds" ]; then continue; fi
            write_and_submit "$s0_sq" "$epsilon" "$n"
            ((job_count++))
            sleep 0.1
        done
    done
done

echo ""
echo "Submitted ${job_count} jobs total  (${#s0_sq_values[@]} s0_sq × ${#epsilons[@]} eps × ${#n_values[@]} n)."
echo "Scripts in: ${SCRIPTS_DIR}"
echo "Monitor with: squeue -u \$USER"
