#!/bin/bash
# =============================================================================
# Submit checkpoint-aware SLURM jobs for the Gibbs objective-perturbation
# intercept logistic regression experiment with hierarchical Beta covariate
# (exact binary y) + private K-norm moment release, with fixed-size
# REPLACE-ONE privacy calibration (private_gibbs_logreg_replace_one.r).
# Same Gibbs settings as the earlier moments sweep (nprop=100, step_beta=0.3).
#
# Varied: s0_sq   in {0.1, 0.5, 1.0, 2.0, 5.0}
#         epsilon in {0.1, 0.3, 1.0, 3.0, 10.0}
#         n       in {100, 200, 500, 1000, 2000}
#
# Result files:
#   results_replace_one/gibbs_logreg_objperturb_intercept_exact_y_betaX_
#     privateMomK9010_s0sq<S>_eps<E>_n<N>_p1_q2_nprop<K>_sbeta<B>_sm<M>_slogk<LK>.rdata
#
# SLURM sends SIGUSR1 10 minutes before the time limit; the job then
# resubmits itself only if a rep checkpoint was written during this window,
# so crashes and zero-progress windows never loop.
# =============================================================================

SCRIPT_NAME="private_gibbs_logreg_replace_one.r"
WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repo root by default
SCRIPTS_DIR="${WORK_DIR}/slurm_scripts_gibbs_logreg_replace_one"
OUTPUT_DIR="${WORK_DIR}/job_outputs"

ACCOUNT="${ACCOUNT:-your_slurm_account}"   # set to your SLURM account
TIME="4:00:00"
PARTITION="cpu"

N_REPS=10
N_BETA_PROPOSALS=100
STEP_BETA=0.3
STEP_M=0.15
STEP_LOG_KAPPA=0.10

s0_sq_values=(0.1 0.5 1.0 2.0 5.0)
epsilons=(0.1 0.3 1.0 3.0 10.0)
n_values=(100 200 500 1000 2000)

SBETA_FMT=$(printf "%.3f" "$STEP_BETA")
SM_FMT=$(printf "%.3f" "$STEP_M")
SLOGK_FMT=$(printf "%.3f" "$STEP_LOG_KAPPA")

mkdir -p "$SCRIPTS_DIR" "$OUTPUT_DIR"

write_and_submit() {
    local s0_sq=$1
    local epsilon=$2
    local n=$3

    local s0sq_fmt=$(printf "%.2f" "$s0_sq")
    local eps_fmt=$(printf  "%.2f" "$epsilon")

    local job_name="gibbs_r1_s0sq${s0_sq}_ep${epsilon}_n${n}"
    local result_stem="${WORK_DIR}/results_replace_one/gibbs_logreg_objperturb_intercept_exact_y_betaX_privateMomK9010_s0sq${s0sq_fmt}_eps${eps_fmt}_n${n}_p1_q2_nprop${N_BETA_PROPOSALS}_sbeta${SBETA_FMT}_sm${SM_FMT}_slogk${SLOGK_FMT}"
    local result_file="${result_stem}.rdata"
    local script_file="${SCRIPTS_DIR}/${job_name}.sh"
    local output_file="${OUTPUT_DIR}/${job_name}.out"
    local error_file="${OUTPUT_DIR}/${job_name}.err"

    cat > "$script_file" << SLURM
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --output=${output_file}
#SBATCH --error=${error_file}
#SBATCH --account=${ACCOUNT}
#SBATCH --time=${TIME}
#SBATCH --partition=${PARTITION}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${N_REPS}
#SBATCH --qos=standby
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

echo "Running: Rscript ${SCRIPT_NAME} ${s0_sq} ${epsilon} ${n} ${N_REPS} ${N_BETA_PROPOSALS} ${STEP_BETA} ${STEP_M} ${STEP_LOG_KAPPA}"
Rscript ${SCRIPT_NAME} ${s0_sq} ${epsilon} ${n} ${N_REPS} ${N_BETA_PROPOSALS} ${STEP_BETA} ${STEP_M} ${STEP_LOG_KAPPA} &
wait \$!
echo "Rscript exited with status \$? at \$(date)"

if [ -f "\${RESULT_FILE}" ]; then
    echo "Result complete."
else
    echo "Rscript ended without a result; NOT resubmitting."
fi
SLURM

    chmod +x "$script_file"
    echo "Submitting: $job_name"
    sbatch "$script_file"
}

echo "Submitting Gibbs intercept exact-y betaX moments logreg jobs (p=1, q=2, n_reps=${N_REPS}, n_beta_proposals=${N_BETA_PROPOSALS}, step_beta=${STEP_BETA}, step_m=${STEP_M}, step_log_kappa=${STEP_LOG_KAPPA})..."
job_count=0

for s0_sq in "${s0_sq_values[@]}"; do
    for epsilon in "${epsilons[@]}"; do
        for n in "${n_values[@]}"; do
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
