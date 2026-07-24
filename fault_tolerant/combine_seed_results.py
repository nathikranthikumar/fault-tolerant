#!/usr/bin/env python3
"""
Combine results from multiple random seeds.

Expected files:
paper_results/
    evaluation_seed_42.csv
    evaluation_seed_43.csv
    evaluation_seed_44.csv
    evaluation_seed_45.csv
    evaluation_seed_46.csv
"""

from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent / "paper_results"

SEEDS = [42, 43, 44, 45, 46]

dfs = []

for seed in SEEDS:

    file = OUTPUT_DIR / f"evaluation_seed_{seed}.csv"

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)

    df["Seed"] = seed

    dfs.append(df)

all_results = pd.concat(dfs, ignore_index=True)

summary = (
    all_results
    .groupby(["Fault", "Severity"], as_index=False)
    .agg({
        "Mean Reward": ["mean", "std"],
        "Reward Std": "mean",
        "Mean Steps": ["mean", "std"],
        "Falls": ["mean", "std"],
        "Fall Rate (%)": ["mean", "std"]
    })
)

summary.columns = [
    "Fault",
    "Severity",
    "Reward Mean",
    "Reward SD",
    "Episode Reward SD",
    "Steps Mean",
    "Steps SD",
    "Falls Mean",
    "Falls SD",
    "Fall Rate Mean",
    "Fall Rate SD"
]

healthy_reward = summary.loc[
    summary["Fault"] == "Healthy",
    "Reward Mean"
].iloc[0]

healthy_steps = summary.loc[
    summary["Fault"] == "Healthy",
    "Steps Mean"
].iloc[0]

summary["Reward Retention (%)"] = (
    summary["Reward Mean"] / healthy_reward * 100
)

summary["Step Retention (%)"] = (
    summary["Steps Mean"] / healthy_steps * 100
)

summary["Reward Loss (%)"] = (
    100 - summary["Reward Retention (%)"]
)

summary["Step Loss (%)"] = (
    100 - summary["Step Retention (%)"]
)

summary["Robustness Score"] = (
    summary["Reward Retention (%)"] +
    summary["Step Retention (%)"]
) / 2

summary = summary.round(3)

save_file = OUTPUT_DIR / "five_seed_summary.csv"

summary.to_csv(save_file, index=False)

print("\n==========================================")
print("Five-seed evaluation summary")
print("==========================================")
print(summary)

print("\nSaved:")
print(save_file)
