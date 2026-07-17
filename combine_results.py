import pandas as pd

files = [
    "May25_19-41-43__Healthy.csv",
    "May25_19-41-43__Mild.csv",
    "May25_19-41-43__Severe.csv",
    "May25_19-41-43__Locked.csv"
]

dfs = []

for f in files:
    df = pd.read_csv(f)
    dfs.append(df)

final_df = pd.concat(dfs, ignore_index=True)

print("\n==========================================")
print(" FINAL FT-PPO EVALUATION TABLE")
print("==========================================\n")

print(final_df)

final_df.to_csv(
    "FINAL_EVALUATION_TABLE.csv",
    index=False
)

print("\nSaved as FINAL_EVALUATION_TABLE.csv")
