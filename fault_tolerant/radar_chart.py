#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------------------------------------------------
# Paths
# ----------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "paper_results"

csv_file = OUTPUT_DIR / "evaluation_results.csv"

df = pd.read_csv(csv_file)

# ----------------------------------------------------------
# Healthy reference
# ----------------------------------------------------------

healthy_reward = df.loc[df["Fault"] == "Healthy", "Mean Reward"].values[0]
healthy_steps = df.loc[df["Fault"] == "Healthy", "Mean Steps"].values[0]

# ----------------------------------------------------------
# Normalized metrics
# ----------------------------------------------------------

df["Reward"] = df["Mean Reward"] / healthy_reward
df["Steps"] = df["Mean Steps"] / healthy_steps
df["Reward Retention"] = df["Reward"]
df["Robustness"] = (
    df["Reward"] + df["Steps"]
) / 2.0

# Stability = 100 - Fall Rate
df["Stability"] = (100 - df["Fall Rate (%)"]) / 100.0

# ----------------------------------------------------------
# Radar axes
# ----------------------------------------------------------

categories = [
    "Reward",
    "Steps",
    "Stability",
    "Robustness",
    "Reward Retention"
]

N = len(categories)

angles = np.linspace(
    0,
    2 * np.pi,
    N,
    endpoint=False
).tolist()

angles += angles[:1]

# ----------------------------------------------------------
# Plot
# ----------------------------------------------------------

fig = plt.figure(figsize=(8,8))

ax = plt.subplot(111, polar=True)

for _, row in df.iterrows():

    values = [

        row["Reward"],

        row["Steps"],

        row["Stability"],

        row["Robustness"],

        row["Reward Retention"]

    ]

    values += values[:1]

    ax.plot(
        angles,
        values,
        linewidth=2,
        label=row["Fault"]
    )

    ax.fill(
        angles,
        values,
        alpha=0.10
    )

# ----------------------------------------------------------

ax.set_xticks(angles[:-1])

ax.set_xticklabels(
    categories,
    fontsize=11
)

ax.set_ylim(0.6,1.2)

ax.set_title(

    "Overall Performance Comparison\nunder Structured Actuator Faults",

    fontsize=14,

    pad=20

)

ax.grid(True)

plt.legend(

    loc="upper right",

    bbox_to_anchor=(1.35,1.10)

)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "radar_chart.png",

    dpi=600,

    bbox_inches="tight"

)

plt.close()

print("Saved radar_chart.png")
