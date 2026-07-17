#!/usr/bin/env python3

"""
Generate publication-quality evaluation tables
for Fault-Tolerant Quadrupedal Locomotion.

Reads evaluation results and exports:
    - evaluation_results.csv
"""
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

# -------------------------------------------------
# Output directory
# -------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "paper_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------
# Read evaluation results
# -------------------------------------------------

csv_path = OUTPUT_DIR / "evaluation_results.csv"

if not csv_path.exists():
    raise FileNotFoundError(csv_path)

df = pd.read_csv(csv_path)

print("\nLoaded evaluation results:\n")
print(df)
# -------------------------------------------------
# Derived metrics
# -------------------------------------------------

healthy_reward = df.loc[
    df["Fault"] == "Healthy",
    "Mean Reward"
].values[0]

healthy_steps = df.loc[
    df["Fault"] == "Healthy",
    "Mean Steps"
].values[0]

# Reward retention
df["Reward Retention (%)"] = (
    df["Mean Reward"] / healthy_reward * 100
)

# Step retention
df["Step Retention (%)"] = (
    df["Mean Steps"] / healthy_steps * 100
)

# Performance loss
df["Reward Loss (%)"] = (
    100 - df["Reward Retention (%)"]
)

df["Step Loss (%)"] = (
    100 - df["Step Retention (%)"]
)

# Simple robustness score
df["Robustness Score"] = (
    0.5 * df["Reward Retention (%)"] +
    0.5 * df["Step Retention (%)"]
)

print("\nDerived metrics:\n")
print(df)
derived_csv = OUTPUT_DIR / "summary_statistics.csv"
# ============================================================
# Figure 1 : Mean Reward
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    df["Fault"],
    df["Mean Reward"]
)

plt.title("Mean Episode Reward under Different Fault Conditions")

plt.xlabel("Fault Condition")

plt.ylabel("Mean Reward")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reward_bar.png",
    dpi=300
)

plt.close()

print("Saved reward_bar.png")

# ============================================================
# Figure 2 : Mean Steps
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    df["Fault"],
    df["Mean Steps"]
)

plt.title("Mean Episode Length")

plt.xlabel("Fault Condition")

plt.ylabel("Average Steps")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "steps_bar.png",
    dpi=300
)

plt.close()

print("Saved steps_bar.png")

# ============================================================
# Figure 3 : Fall Rate
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    df["Fault"],
    df["Fall Rate (%)"]
)

plt.title("Fall Rate")

plt.xlabel("Fault Condition")

plt.ylabel("Fall Rate (%)")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fall_rate_bar.png",
    dpi=300
)

plt.close()

print("Saved fall_rate_bar.png")

# ============================================================
# Figure 4 : Reward Retention
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    df["Fault"],
    df["Reward Retention (%)"]
)

plt.title("Reward Retention")

plt.xlabel("Fault Condition")

plt.ylabel("Retention (%)")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "reward_retention_bar.png",
    dpi=300
)

plt.close()

print("Saved reward_retention_bar.png")

# ============================================================
# Figure 5 : Robustness Score
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    df["Fault"],
    df["Robustness Score"]
)

plt.title("Robustness Score")

plt.xlabel("Fault Condition")

plt.ylabel("Score")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "robustness_score_bar.png",
    dpi=300
)

plt.close()

print("Saved robustness_score_bar.png")

df.to_csv(
    derived_csv,
    index=False
)

print("\nSaved:", derived_csv)
print("\nSaved:", csv_path)
print("\n")
print(df)

# ============================================================
# Generate LaTeX Table
# ============================================================

latex_path = OUTPUT_DIR / "comparison_table.tex"

table_df = df[
    [
        "Fault",
        "Severity",
        "Mean Reward",
        "Reward Std",
        "Mean Steps",
        "Falls",
        "Fall Rate (%)",
    ]
].copy()

table_df = table_df.round(
    {
        "Severity": 1,
        "Mean Reward": 3,
        "Reward Std": 3,
        "Mean Steps": 2,
        "Fall Rate (%)": 1,
    }
)

latex = table_df.to_latex(
    index=False,
    caption="Performance comparison under structured actuator fault conditions.",
    label="tab:fault_results",
    float_format="%.3f"
)

with open(latex_path, "w") as f:
    f.write(latex)

print("Saved comparison_table.tex")
