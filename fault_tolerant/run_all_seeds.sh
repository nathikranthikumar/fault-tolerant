#!/bin/bash

SEEDS=(42 43 44 45 46)

for SEED in "${SEEDS[@]}"
do
    echo "==================================="
    echo "Running Seed $SEED"
    echo "==================================="

    python evaluate_fault_tolerant_policy.py --seed $SEED

    echo ""
done

echo "==================================="
echo "All runs completed."
echo "==================================="
