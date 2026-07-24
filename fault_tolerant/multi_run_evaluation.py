#!/usr/bin/env python3
"""
===========================================================
Multi-Run Fault Evaluation
===========================================================

Runs all fault conditions multiple times and saves results.

Author:
Kranthi Kumar
===========================================================
"""

import os
import random


from evaluate_fault_tolerant_policy import (
    create_environment,
    load_policy,
    evaluate_fault,
)

import numpy as np
import pandas as pd
import torch

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

NUM_RUNS = 5

SEEDS = [42, 43, 44, 45, 46]

FAULTS = [

    ("Healthy", "healthy", 1.0, [0,1,2]),

    ("Weak60", "weak", 0.6, [0,1,2]),

    ("Weak30", "weak", 0.3, [0,1,2]),

    ("Dead", "dead", 0.0, [0,1,2]),

    ("Stuck", "stuck", 1.0, [0,1,2]),

    ("Noisy", "noisy", 1.0, [0,1,2]),

]

OUTPUT_DIR = "paper_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------
# Main
# --------------------------------------------------------

all_results = []

for run_idx, seed in enumerate(SEEDS, start=1):

    print("\n" + "="*70)
    print(f"RUN {run_idx}/{NUM_RUNS}")
    print(f"Seed : {seed}")
    print("="*70)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env, train_cfg = create_environment()

    policy = load_policy(env, train_cfg)

    run_folder = os.path.join(
        OUTPUT_DIR,
        f"run_{run_idx}"
    )

    os.makedirs(run_folder, exist_ok=True)

    for fault_name, fault_type, severity, joints in FAULTS:

        result = evaluate_fault(
            env,
            policy,
            fault_name,
            fault_type,
            severity,
            joints
        )

        result["Run"] = run_idx
        result["Seed"] = seed

        all_results.append(result)

        pd.DataFrame([result]).to_csv(

            os.path.join(
                run_folder,
                f"{fault_name}.csv"
            ),

            index=False

        )

    del env
    torch.cuda.empty_cache()

# --------------------------------------------------------
# Save combined results
# --------------------------------------------------------

results = pd.DataFrame(all_results)

results.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "all_runs.csv"
    ),

    index=False

)

print("\nSaved all_runs.csv")

# --------------------------------------------------------
# Aggregate
# --------------------------------------------------------

summary = results.groupby("fault").agg(

    Reward_Mean=("reward_mean","mean"),

    Reward_SD=("reward_mean","std"),

    Steps_Mean=("steps_mean","mean"),

    Steps_SD=("steps_mean","std"),

    FallRate_Mean=("fall_rate","mean"),

    FallRate_SD=("fall_rate","std")

).reset_index()

summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "aggregated_results.csv"
    ),

    index=False

)

print("\nSaved aggregated_results.csv")

print("\nFinished.")
