from pathlib import Path
import pandas as pd
import zipfile

folder = Path("fault_tolerant/paper_results")

files = sorted(folder.glob(
    "evaluation_a1_*_ckpt5000_weak45_joint*_seed42_30ep_*.csv"
))

print("CSV files found:", len(files))

if len(files) != 48:
    raise RuntimeError(f"Expected 48 CSV files, found {len(files)}")

records = []

for path in files:
    name = path.name

    if name.startswith("evaluation_a1_fault_tolerant_revision_"):
        policy = "FT-PPO"
        prefix = "evaluation_a1_fault_tolerant_revision_"

    elif name.startswith("evaluation_a1_clean_ppo_baseline_revision_"):
        policy = "Clean PPO"
        prefix = "evaluation_a1_clean_ppo_baseline_revision_"

    else:
        raise ValueError(f"Unrecognized filename: {name}")

    # The extracted run name intentionally has no trailing underscore.
    run = name.split(prefix, 1)[1].split("_ckpt5000", 1)[0]

    joint = int(
        name.split("_weak45_joint", 1)[1].split("_", 1)[0]
    )

    df = pd.read_csv(path)

    if len(df) != 1:
        raise ValueError(f"Expected one row in {name}, found {len(df)}")

    row = df.iloc[0].to_dict()

    row.update({
        "Policy": policy,
        "Training Run": run,
        "Joint Index": joint,
        "CSV": name
    })

    records.append(row)

data = pd.DataFrame(records)

expected_runs = {
    "FT-PPO": {
        "Nov11_09-19-17",
        "Nov13_08-55-42"
    },
    "Clean PPO": {
        "Nov12_14-53-43",
        "Nov13_20-14-24"
    }
}

# Validate policies and training runs.
assert set(data["Policy"]) == {"FT-PPO", "Clean PPO"}

for policy, runs in expected_runs.items():
    actual_runs = set(
        data.loc[data["Policy"] == policy, "Training Run"]
    )

    assert actual_runs == runs, (
        f"Run mismatch for {policy}: "
        f"expected {runs}, found {actual_runs}"
    )

# Validate experimental conditions.
assert set(data["Fault"]) == {"Weak45"}
assert set(data["Fault Type"]) == {"weak"}

assert (
    data["Severity"].astype(float).sub(0.45).abs().max() < 1e-6
)

assert set(data["Episodes"].astype(int)) == {30}
assert set(data["Seed"].astype(int)) == {42}
assert set(data["Joint Index"]) == set(range(12))

# Every policy/run combination must contain all 12 joints.
keys = ["Policy", "Training Run", "Joint Index"]

assert not data.duplicated(keys).any(), "Duplicate conditions found"

for policy, runs in expected_runs.items():
    for run in runs:
        subset = data[
            (data["Policy"] == policy) &
            (data["Training Run"] == run)
        ]

        assert len(subset) == 12, (
            f"Expected 12 conditions for {policy}, {run}; "
            f"found {len(subset)}"
        )

        assert set(subset["Joint Index"]) == set(range(12))

# Save combined results.
combined_csv = folder / "weak45_full_matrix_48_conditions.csv"
data.to_csv(combined_csv, index=False)

# Create archive of the original 48 evaluation CSVs.
archive = folder / "weak45_full_matrix_48_conditions.zip"

with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(path, arcname=path.name)

print("\n======================================")
print("WEAK45 VALIDATION PASSED")
print("======================================")
print("Conditions:", len(data))
print("Total episodes:", int(data["Episodes"].sum()))
print("Policies:", data["Policy"].nunique())
print("Training runs:", data["Training Run"].nunique())
print("Actuators per policy/run:", 12)

print("\nRUN-LEVEL SUMMARY")

summary = data.groupby(
    ["Policy", "Training Run"]
).agg(
    Conditions=("Joint Index", "count"),
    Mean_Reward=("Reward Mean", "mean"),
    Mean_Reward_SD=("Reward Std", "mean"),
    Mean_Steps=("Steps Mean", "mean"),
    Total_Falls=("Falls", "sum"),
    Total_Episodes=("Episodes", "sum")
).reset_index()

summary["Fall_Rate_Percent"] = (
    100 * summary["Total_Falls"] /
    summary["Total_Episodes"]
)

print(summary.to_string(index=False))

print("\nFILES CREATED:")
print(combined_csv)
print(archive)
print("\nAll checks passed.")
