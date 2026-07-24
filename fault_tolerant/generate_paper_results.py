#!/usr/bin/env python3

"""
=============================================================
Generate Publication-Quality Results
Fault-Tolerant Quadrupedal Locomotion

Automatically merges all evaluation_seed_*.csv files.
=============================================================
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).resolve().parent / "paper_results"

# -------------------------------------------------------
# Read evaluation files
# -------------------------------------------------------

seed_files = sorted(OUTPUT_DIR.glob("evaluation_seed_*.csv"))

if len(seed_files) == 0:

    csv_path = OUTPUT_DIR / "evaluation_results.csv"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

else:

    dfs = []

    for f in seed_files:
        dfs.append(pd.read_csv(f))

    df_all = pd.concat(dfs, ignore_index=True)

    df = (
        df_all
        .groupby(["Fault", "Severity"], as_index=False)
        .agg({
            "Mean Reward":"mean",
            "Reward Std":"mean",
            "Mean Steps":"mean",
            "Falls":"mean",
            "Fall Rate (%)":"mean"
        })
    )

print("\nEvaluation Results\n")
print(df)

# -------------------------------------------------------
# Derived metrics
# -------------------------------------------------------

healthy_reward = df.loc[
    df["Fault"]=="Healthy",
    "Mean Reward"
].iloc[0]

healthy_steps = df.loc[
    df["Fault"]=="Healthy",
    "Mean Steps"
].iloc[0]

df["Reward Retention (%)"] = (
    df["Mean Reward"]/healthy_reward*100
)

df["Step Retention (%)"] = (
    df["Mean Steps"]/healthy_steps*100
)

df["Reward Loss (%)"] = (
    100-df["Reward Retention (%)"]
)

df["Step Loss (%)"] = (
    100-df["Step Retention (%)"]
)

df["Robustness Score"] = (
    0.5*df["Reward Retention (%)"]+
    0.5*df["Step Retention (%)"]
)

print("\nDerived Metrics\n")
print(df)

# -------------------------------------------------------
# Save CSV
# -------------------------------------------------------

summary_csv = OUTPUT_DIR/"summary_statistics.csv"

df.to_csv(summary_csv,index=False)

print("\nSaved:",summary_csv)

evaluation_csv = OUTPUT_DIR/"evaluation_results.csv"

df.to_csv(evaluation_csv,index=False)

print("Saved:",evaluation_csv)

# -------------------------------------------------------
# Plot helper
# -------------------------------------------------------

def save_bar(column,title,ylabel,filename):

    plt.figure(figsize=(8,5))

    plt.bar(df["Fault"],df[column])

    plt.title(title)

    plt.xlabel("Fault Condition")

    plt.ylabel(ylabel)

    plt.grid(axis="y",alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR/filename,
        dpi=300
    )

    plt.close()

    print("Saved",filename)

# -------------------------------------------------------

save_bar(
    "Mean Reward",
    "Mean Episode Reward",
    "Reward",
    "reward_bar.png"
)

save_bar(
    "Mean Steps",
    "Average Episode Length",
    "Steps",
    "steps_bar.png"
)

save_bar(
    "Fall Rate (%)",
    "Fall Rate",
    "Fall Rate (%)",
    "fall_rate_bar.png"
)

save_bar(
    "Reward Retention (%)",
    "Reward Retention",
    "Retention (%)",
    "reward_retention_bar.png"
)

save_bar(
    "Robustness Score",
    "Robustness Score",
    "Score",
    "robustness_score_bar.png"
)

# -------------------------------------------------------
# Latex table
# -------------------------------------------------------

table = df[
[
"Fault",
"Severity",
"Mean Reward",
"Reward Std",
"Mean Steps",
"Falls",
"Fall Rate (%)"
]
].round(3)

latex_path = OUTPUT_DIR/"comparison_table.tex"

table.to_latex(
    latex_path,
    index=False,
    caption="Performance comparison under structured actuator fault conditions.",
    label="tab:fault_results"
)

print("Saved comparison_table.tex")
