import pandas as pd

# =========================================================
# LOAD BASELINE PPO RESULTS
# =========================================================

baseline_files = {
    "Healthy": "May23_16-27-22__Healthy.csv",
    "Mild": "May23_16-27-22__Mild.csv",
    "Severe": "May23_16-27-22__Severe.csv",
    "Locked": "May23_16-27-22__Locked.csv"
}

# =========================================================
# LOAD FT-PPO RESULTS
# =========================================================

ftppo_files = {
    "Healthy": "May25_19-41-43__Healthy.csv",
    "Mild": "May25_19-41-43__Mild.csv",
    "Severe": "May25_19-41-43__Severe.csv",
    "Locked": "May25_19-41-43__Locked.csv"
}

# =========================================================
# CREATE COMPARISON TABLE
# =========================================================

rows = []

for severity in baseline_files.keys():

    base_df = pd.read_csv(baseline_files[severity])
    ft_df   = pd.read_csv(ftppo_files[severity])

    rows.append({
        "Severity": severity,

        "Baseline Survival":
            base_df["Survival"][0],

        "FT-PPO Survival":
            ft_df["Survival"][0],

        "Baseline Tracking":
            base_df["TrackingError"][0],

        "FT-PPO Tracking":
            ft_df["TrackingError"][0],

        "Baseline Recovery":
            base_df["RecoveryRate"][0],

        "FT-PPO Recovery":
            ft_df["RecoveryRate"][0]
    })

# =========================================================
# FINAL TABLE
# =========================================================

comparison_df = pd.DataFrame(rows)

print("\n==============================================")
print(" BASELINE PPO vs FT-PPO COMPARISON")
print("==============================================\n")

print(comparison_df)

comparison_df.to_csv(
    "PPO_vs_FTPPO_COMPARISON.csv",
    index=False
)

print("\nSaved as PPO_vs_FTPPO_COMPARISON.csv")
