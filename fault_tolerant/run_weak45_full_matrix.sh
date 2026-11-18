#!/usr/bin/env bash
set -Eeuo pipefail

# ------------------------------------------------------------
# Weak45 evaluation matrix
# 2 policies x 2 training runs x 12 individual actuators
# 30 episodes per condition; evaluation seed 42
# ------------------------------------------------------------

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "ERROR: Activate the isaacgym conda environment first."
    exit 1
fi

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

ROOT="$HOME/legged_gym"
cd "$ROOT"

EPISODES=30
SEED=42
FAULT="Weak45"

LOG_DIR="fault_tolerant/paper_results/weak45_matrix_logs"
mkdir -p "$LOG_DIR"

FT_EVALUATOR="fault_tolerant/evaluate_fault_tolerant_policy.py"
CLEAN_EVALUATOR="fault_tolerant/evaluate_clean_ppo_baseline.py"

# Verify evaluator scripts.
for file in "$FT_EVALUATOR" "$CLEAN_EVALUATOR"; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: Missing evaluator: $file"
        exit 1
    fi
done

# Policy, training run, checkpoint, evaluator.
RUNS=(
    "FT-PPO|Nov11_09-19-17_|logs/a1_fault_tolerant_revision/Nov11_09-19-17_/model_5000.pt|$FT_EVALUATOR"
    "FT-PPO|Nov13_08-55-42_|logs/a1_fault_tolerant_revision/Nov13_08-55-42_/model_5000.pt|$FT_EVALUATOR"
    "Clean-PPO|Nov12_14-53-43_|logs/a1_clean_ppo_baseline_revision/Nov12_14-53-43_/model_5000.pt|$CLEAN_EVALUATOR"
    "Clean-PPO|Nov13_20-14-24_|logs/a1_clean_ppo_baseline_revision/Nov13_20-14-24_/model_5000.pt|$CLEAN_EVALUATOR"
)

# Verify every checkpoint before starting any evaluation.
echo "========== CHECKPOINT VALIDATION =========="

for entry in "${RUNS[@]}"; do
    IFS='|' read -r policy run_name checkpoint evaluator <<< "$entry"

    if [[ ! -f "$checkpoint" ]]; then
        echo "ERROR: Checkpoint not found:"
        echo "  $checkpoint"
        exit 1
    fi

    echo "PASS: $policy | $run_name"
    echo "      $checkpoint"
done

echo
echo "========== EVALUATION CONFIGURATION =========="
echo "Fault       : $FAULT"
echo "Severity    : 0.45"
echo "Seed        : $SEED"
echo "Episodes    : $EPISODES"
echo "Actuators   : 12"
echo "Checkpoints : 4"
echo "Conditions  : 48"
echo "Total eps   : 1440"
echo "=============================================="

read -r -p "Start the complete Weak45 evaluation matrix? Type YES: " confirm

if [[ "$confirm" != "YES" ]]; then
    echo "Evaluation cancelled. No experiments were started."
    exit 0
fi

START_TIME=$SECONDS
completed=0
total=48

for entry in "${RUNS[@]}"; do
    IFS='|' read -r policy run_name checkpoint evaluator <<< "$entry"

    echo
    echo "################################################"
    echo "POLICY: $policy"
    echo "RUN:    $run_name"
    echo "################################################"

    for joint in $(seq 0 11); do
        completed=$((completed + 1))

        log_file="$LOG_DIR/${policy}_${run_name}_Weak45_joint${joint}_seed${SEED}.log"

        echo
        echo "========== CONDITION $completed / $total =========="
        echo "Policy      : $policy"
        echo "Training run: $run_name"
        echo "Joint       : $joint"
        echo "Episodes    : $EPISODES"
        echo "Log         : $log_file"

        python "$evaluator" \
            --fault "$FAULT" \
            --joint "$joint" \
            --seed "$SEED" \
            --episodes "$EPISODES" \
            --run-name "$run_name" \
            2>&1 | tee "$log_file"

        echo "COMPLETED: $completed / $total"
    done
done

ELAPSED=$((SECONDS - START_TIME))

echo
echo "================================================"
echo "WEAK45 FULL MATRIX COMPLETED"
echo "Conditions completed: $completed / $total"
echo "Total episodes:       $((completed * EPISODES))"
echo "Elapsed seconds:      $ELAPSED"
echo "CSV directory:        fault_tolerant/paper_results/"
echo "Log directory:        $LOG_DIR"
echo "================================================"
