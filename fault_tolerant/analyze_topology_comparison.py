from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

BASE = Path("fault_tolerant/paper_results/topology_comparison")
RAW = BASE / "all_episode_results_raw.csv"

# Expected evaluation design
EXPECTED_POLICIES = 6
EXPECTED_CONDITIONS = 102
EXPECTED_EPISODES_PER_CONDITION = 30
EXPECTED_TOTAL_EPISODES = 3060

LEG_JOINTS = {
    (0, 1, 2): "FL",
    (3, 4, 5): "FR",
    (6, 7, 8): "RL",
    (9, 10, 11): "RR",
}

METRICS = [
    "episode_reward",
    "episode_steps",
    "forward_rmse",
    "lateral_rmse",
    "planar_rmse",
    "yaw_rmse",
]

RATE_COLUMNS = [
    "terminated",
    "timeout",
    "fall",
    "survived_window",
    "evaluation_horizon_reached",
]


def fail(message):
    print(f"\nERROR: {message}")
    sys.exit(1)


def as_bool(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    return np.nan


def parse_joints(value):
    if pd.isna(value):
        return tuple()
    numbers = re.findall(r"\d+", str(value))
    return tuple(sorted(int(x) for x in numbers))


def identify_policy(label):
    label = str(label)

    if label.startswith("CleanPPO_"):
        family = "CleanPPO"
    elif label.startswith("LegGroupedFT_"):
        family = "LegGroupedFT"
    elif label.startswith("IndependentJointPPO_"):
        family = "IndependentJointPPO"
    else:
        fail(f"Unrecognized policy label: {label}")

    match = re.search(r"Seed(\d+)$", label)
    if not match:
        fail(f"Could not extract training seed from: {label}")

    return family, int(match.group(1))


def identify_topology(row):
    if str(row["fault"]).strip().lower() == "healthy":
        return "Healthy"

    joints = row["_joint_tuple"]
    if joints in LEG_JOINTS:
        return "CompleteLeg"

    if len(joints) == 3:
        return "IndependentJoint"

    return "Unknown"


def summarize_groups(df, group_columns):
    """Summarize episode metrics and event rates for each group."""
    records = []

    for keys, group in df.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)

        record = dict(zip(group_columns, keys))
        record["n_episodes"] = len(group)

        # Means and sample standard deviations across episodes.
        for metric in METRICS:
            if metric in group.columns:
                values = pd.to_numeric(group[metric], errors="coerce")
                record[f"{metric}_mean"] = values.mean()
                record[f"{metric}_std"] = values.std(ddof=1)
                record[f"{metric}_n"] = values.count()

        # Rates are reported as percentages.
        for column in RATE_COLUMNS:
            if column in group.columns:
                values = group[column].map(as_bool).dropna()
                record[f"{column}_percent"] = (
                    values.mean() * 100 if len(values) else np.nan
                )
                record[f"{column}_count"] = (
                    int(values.sum()) if len(values) else 0
                )

        records.append(record)

    return pd.DataFrame(records)


def main():
    if not RAW.exists():
        fail(f"Raw data file not found: {RAW}")

    df = pd.read_csv(RAW)

    # Accept either original evaluator naming or audited naming.
    if "policy_label" not in df.columns:
        if "policy" in df.columns:
            df = df.rename(columns={"policy": "policy_label"})
        else:
            fail("Neither 'policy_label' nor 'policy' exists in the raw CSV.")

    required = [
        "policy_label", "fault", "target", "joints",
        "episode", "episode_reward", "episode_steps",
        "terminated", "timeout", "fall", "survived_window",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        fail(f"Missing required columns: {missing}")

    # Normalize metric columns and event flags.
    for column in METRICS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in RATE_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(as_bool)

    df["policy_family"] = ""
    df["training_seed"] = 0

    for label in df["policy_label"].dropna().unique():
        family, seed = identify_policy(label)
        mask = df["policy_label"] == label
        df.loc[mask, "policy_family"] = family
        df.loc[mask, "training_seed"] = seed

    df["_joint_tuple"] = df["joints"].map(parse_joints)
    df["evaluation_topology"] = df.apply(identify_topology, axis=1)

    if (df["evaluation_topology"] == "Unknown").any():
        bad = df.loc[
            df["evaluation_topology"] == "Unknown",
            ["fault", "target", "joints"]
        ].drop_duplicates()
        fail(
            "Could not classify one or more fault targets. "
            "Inspect these rows:\n" + bad.to_string(index=False)
        )

    # Confirm the audited dataset still has the expected structure.
    condition_keys = ["policy_label", "fault", "target"]
    condition_sizes = df.groupby(condition_keys, dropna=False).size()

    print("=" * 72)
    print("TOPOLOGY COMPARISON STATISTICAL ANALYSIS")
    print("=" * 72)
    print(f"Raw episode rows: {len(df)}")
    print(f"Unique policies: {df['policy_label'].nunique()}")
    print(f"Unique conditions: {len(condition_sizes)}")

    if len(df) != EXPECTED_TOTAL_EPISODES:
        fail(f"Expected {EXPECTED_TOTAL_EPISODES} rows, found {len(df)}")

    if df["policy_label"].nunique() != EXPECTED_POLICIES:
        fail(f"Expected {EXPECTED_POLICIES} policies")

    if len(condition_sizes) != EXPECTED_CONDITIONS:
        fail(f"Expected {EXPECTED_CONDITIONS} conditions")

    if not (condition_sizes == EXPECTED_EPISODES_PER_CONDITION).all():
        fail("At least one condition does not contain exactly 30 episodes.")

    # A. Each policy/checkpoint × fault × target condition.
    condition_summary = summarize_groups(
        df,
        ["policy_label", "policy_family", "training_seed",
         "fault", "evaluation_topology", "target", "joints"]
    )

    # B. Policy-family comparison, pooling the two training seeds and
    # the four targets within each evaluation topology.
    policy_fault_summary = summarize_groups(
        df,
        ["policy_family", "fault", "evaluation_topology"]
    )
    policy_fault_summary["n_conditions"] = policy_fault_summary.apply(
        lambda row: df[
            (df["policy_family"] == row["policy_family"])
            & (df["fault"] == row["fault"])
            & (df["evaluation_topology"] == row["evaluation_topology"])
        ][condition_keys].drop_duplicates().shape[0],
        axis=1,
    )

    # C. Seed-level summary, retaining each training seed separately.
    seed_comparison = summarize_groups(
        df,
        ["policy_family", "training_seed", "fault", "evaluation_topology"]
    )
    seed_comparison["n_conditions"] = seed_comparison.apply(
        lambda row: df[
            (df["policy_family"] == row["policy_family"])
            & (df["training_seed"] == row["training_seed"])
            & (df["fault"] == row["fault"])
            & (df["evaluation_topology"] == row["evaluation_topology"])
        ][condition_keys].drop_duplicates().shape[0],
        axis=1,
    )

    # D. Seed comparison by individual target. This prevents leg/joint
    # target differences from being hidden by topology-level averages.
    seed_target_comparison = summarize_groups(
        df,
        ["policy_family", "training_seed", "fault",
         "evaluation_topology", "target", "joints"]
    )

    # Save CSV summaries.
    outputs = {
        "condition_level_summary.csv": condition_summary,
        "policy_fault_summary.csv": policy_fault_summary,
        "seed_comparison.csv": seed_comparison,
        "seed_target_comparison.csv": seed_target_comparison,
    }

    for filename, table in outputs.items():
        path = BASE / filename
        table.to_csv(path, index=False)
        print(f"Saved: {path} ({len(table)} rows)")

    # Save consolidated Excel workbook.
    workbook = BASE / "paper_results_tables.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        condition_summary.to_excel(
            writer, sheet_name="Condition_Summary", index=False
        )
        policy_fault_summary.to_excel(
            writer, sheet_name="Policy_Fault", index=False
        )
        seed_comparison.to_excel(
            writer, sheet_name="Seed_Comparison", index=False
        )
        seed_target_comparison.to_excel(
            writer, sheet_name="Seed_By_Target", index=False
        )

        # Make sheets easier to inspect.
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column_cells in sheet.columns:
                letter = column_cells[0].column_letter
                max_length = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in column_cells[:200]
                )
                sheet.column_dimensions[letter].width = min(
                    max(max_length + 2, 12), 32
                )

    print(f"Saved Excel workbook: {workbook}")

    print("\n" + "=" * 72)
    print("SUMMARY CHECK")
    print("=" * 72)
    print("\nConditions per policy:")
    print(condition_summary.groupby("policy_label").size().to_string())

    print("\nPolicy-family comparison rows:")
    print(len(policy_fault_summary))

    print("\nSeed comparison rows:")
    print(len(seed_comparison))

    print("\nEvaluation topology counts:")
    print(
        df.groupby(["fault", "evaluation_topology"])
          .size()
          .to_string()
    )

    print("\nPASS: Statistical summary files generated.")
    print("Original all_episode_results_raw.csv was not modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
