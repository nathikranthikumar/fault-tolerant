#!/usr/bin/env bash
set -euo pipefail

cd ~/legged_gym

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

EPISODES=30
EVAL_SEED=42

FAULTS=(Dead Weak30)
LEGS=(FR RL RR)

FT_RUNS=(
    Nov11_09-19-17_
    Nov13_08-55-42_
)

CLEAN_RUNS=(
    Nov12_14-53-43_
    Nov13_20-14-24_
)

FT_SCRIPT="fault_tolerant/evaluate_fault_tolerant_policy.py"
CLEAN_SCRIPT="fault_tolerant/evaluate_clean_ppo_baseline.py"

RESULTS="fault_tolerant/paper_results"

mkdir -p "$RESULTS"

run_condition() {
    local script="$1"
    local run="$2"
    local fault="$3"
    local leg="$4"
    local joint="$5"

    local run_id="${run%_}"

    local pattern="${RESULTS}/evaluation_*_${run_id}_ckpt5000_${fault,,}_joint${joint}_seed${EVAL_SEED}_${EPISODES}ep_*.csv"

    # Skip only if a previous completed CSV exists.
    local existing
    existing=$(compgen -G "$pattern" || true)

    if [[ -n "$existing" ]]; then
        echo "SKIP: $run_id $fault $leg joint$joint (CSV already exists)"
        return
    fi

    echo
    echo "============================================================"
    echo "RUN: $run_id | $fault | $leg | joint $joint"
    echo "============================================================"

    python "$script" \
        --run-name "$run" \
        --fault "$fault" \
        --joint "$joint" \
        --seed "$EVAL_SEED" \
        --episodes "$EPISODES"

    echo "COMPLETED: $run_id $fault $leg joint$joint"
}

for leg in "${LEGS[@]}"; do

    case "$leg" in
        FR) joints=(3 4 5) ;;
        RL) joints=(6 7 8) ;;
        RR) joints=(9 10 11) ;;
        *) echo "Unknown leg: $leg"; exit 1 ;;
    esac

    for fault in "${FAULTS[@]}"; do

        for joint in "${joints[@]}"; do

            for run in "${FT_RUNS[@]}"; do
                run_condition "$FT_SCRIPT" "$run" "$fault" "$leg" "$joint"
            done

            for run in "${CLEAN_RUNS[@]}"; do
                run_condition "$CLEAN_SCRIPT" "$run" "$fault" "$leg" "$joint"
            done

        done
    done
done

echo
echo "============================================================"
echo "REMAINING-LEG EVALUATION BATCH FINISHED"
echo "============================================================"
echo "Expected conditions: 72"
echo "Results directory: $RESULTS"
