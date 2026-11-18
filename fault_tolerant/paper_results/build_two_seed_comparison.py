from pathlib import Path
import csv
import glob
import hashlib
import json

ROOT = Path("fault_tolerant/paper_results")
OUTPUT = ROOT / "two_seed_single_actuator_comparison"

EXPERIMENTS = {
    ("Fault-tolerant PPO", 1): (
        "evaluation_a1_fault_tolerant_revision_Nov11_09-19-17_ckpt5000"
    ),
    ("Fault-tolerant PPO", 2): (
        "evaluation_a1_fault_tolerant_revision_Nov13_08-55-42_ckpt5000"
    ),
    ("Clean PPO", 1): (
        "evaluation_a1_clean_ppo_baseline_revision_Nov12_14-53-43_ckpt5000"
    ),
    ("Clean PPO", 2): (
        "evaluation_a1_clean_ppo_baseline_revision_Nov13_20-14-24_ckpt5000"
    ),
}

FAULTS = ["dead", "weak30"]

def get_one_file(prefix, fault):
    pattern = str(
        ROOT / f"{prefix}_{fault}_joint0_seed42_30ep_*.csv"
    )
    matches = glob.glob(pattern)

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one CSV for {pattern}, found {len(matches)}:\n"
            + "\n".join(matches)
        )
    return Path(matches[0])

def read_result(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 1:
        raise RuntimeError(f"Expected one summary row in {path}, got {len(rows)}")

    row = rows[0]

    required = [
        "Fault", "Leg", "Joints", "Fault Type", "Severity",
        "Reward Mean", "Reward Std", "Steps Mean", "Falls",
        "Fall Rate (%)", "Episodes", "Seed"
    ]
    missing = [key for key in required if key not in row]
    if missing:
        raise RuntimeError(f"Missing columns in {path}: {missing}")

    if int(row["Episodes"]) != 30 or int(row["Seed"]) != 42:
        raise RuntimeError(f"Unexpected episode count or evaluation seed: {path}")

    if row["Leg"] != "FL_J0" or row["Joints"] != "[0]":
        raise RuntimeError(f"Unexpected actuator specification: {path}")

    return {
        "Fault": row["Fault"],
        "Policy": None,
        "Training Seed": None,
        "Evaluation Seed": int(row["Seed"]),
        "Episodes": int(row["Episodes"]),
        "Reward Mean": float(row["Reward Mean"]),
        "Reward Std (within evaluation)": float(row["Reward Std"]),
        "Steps Mean": float(row["Steps Mean"]),
        "Falls": int(row["Falls"]),
        "Fall Rate (%)": float(row["Fall Rate (%)"]),
        "Leg": row["Leg"],
        "Joints": row["Joints"],
        "Source CSV": str(path),
    }

records = []
source_hashes = {}

for (policy, training_seed), prefix in EXPERIMENTS.items():
    for fault in FAULTS:
        path = get_one_file(prefix, fault)
        record = read_result(path)
        record["Policy"] = policy
        record["Training Seed"] = training_seed
        records.append(record)

        source_hashes[str(path)] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

# Four conditions per seed: two policies x two fault types.
if len(records) != 8:
    raise RuntimeError(f"Expected 8 individual evaluation records, got {len(records)}")

# Validate that each policy/fault combination has both training seeds.
for policy in ["Fault-tolerant PPO", "Clean PPO"]:
    for fault in ["Dead", "Weak30"]:
        selected = [
            r for r in records
            if r["Policy"] == policy and r["Fault"] == fault
        ]
        if sorted(r["Training Seed"] for r in selected) != [1, 2]:
            raise RuntimeError(f"Missing training seed for {policy}, {fault}")

summary = []

for policy in ["Fault-tolerant PPO", "Clean PPO"]:
    for fault in ["Dead", "Weak30"]:
        selected = [
            r for r in records
            if r["Policy"] == policy and r["Fault"] == fault
        ]

        summary.append({
            "Fault": fault,
            "Policy": policy,
            "Training Seeds": "1, 2",
            "Number of Training Seeds": 2,
            "Episodes per Training Seed": 30,
            "Reward Mean (average of seed means)": sum(
                r["Reward Mean"] for r in selected
            ) / 2,
            "Reward Std Seed 1": next(
                r["Reward Std (within evaluation)" ]
                for r in selected if r["Training Seed"] == 1
            ),
            "Reward Std Seed 2": next(
                r["Reward Std (within evaluation)" ]
                for r in selected if r["Training Seed"] == 2
            ),
            "Steps Mean (average of seed means)": sum(
                r["Steps Mean"] for r in selected
            ) / 2,
            "Falls Mean per 30 Episodes": sum(
                r["Falls"] for r in selected
            ) / 2,
            "Fall Rate (%) (average across seeds)": sum(
                r["Fall Rate (%)"] for r in selected
            ) / 2,
        })

# Calculate fault-tolerant improvement relative to clean PPO.
for fault in FAULTS:
    ft = next(
        r for r in summary
        if r["Fault"].lower() == fault and r["Policy"] == "Fault-tolerant PPO"
    )
    clean = next(
        r for r in summary
        if r["Fault"].lower() == fault and r["Policy"] == "Clean PPO"
    )

    ft["Reward Improvement (%)"] = (
        (ft["Reward Mean (average of seed means)"] /
         clean["Reward Mean (average of seed means)"] - 1) * 100
    )

    ft["Survival Steps Improvement (%)"] = (
        (ft["Steps Mean (average of seed means)"] /
         clean["Steps Mean (average of seed means)"] - 1) * 100
    )

    ft["Fall Rate Difference (percentage points)"] = (
        ft["Fall Rate (%) (average across seeds)"] -
        clean["Fall Rate (%) (average across seeds)"]
    )

# Write individual-seed results.
individual_path = OUTPUT.with_name(OUTPUT.name + "_individual.csv")
individual_path.parent.mkdir(parents=True, exist_ok=True)

with individual_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

# Write two-seed summary.
summary_path = OUTPUT.with_name(OUTPUT.name + "_summary.csv")
with summary_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    writer.writeheader()
    writer.writerows(summary)

# Write source hashes and checkpoint hashes.
checkpoint_paths = {
    "Fault-tolerant PPO seed 1":
        Path("logs/a1_fault_tolerant_revision/Nov11_09-19-17_/model_5000.pt"),
    "Fault-tolerant PPO seed 2":
        Path("logs/a1_fault_tolerant_revision/Nov13_08-55-42_/model_5000.pt"),
    "Clean PPO seed 1":
        Path("logs/a1_clean_ppo_baseline_revision/Nov12_14-53-43_/model_5000.pt"),
    "Clean PPO seed 2":
        Path("logs/a1_clean_ppo_baseline_revision/Nov13_20-14-24_/model_5000.pt"),
}

checkpoint_hashes = {}
for label, path in checkpoint_paths.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    checkpoint_hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {
    "comparison": "A1 single-actuator fault evaluation",
    "fault_conditions": ["Dead", "Weak30"],
    "affected_actuator": "FL_J0 (joint 0)",
    "evaluation_seed": 42,
    "episodes_per_condition_per_training_seed": 30,
    "training_seeds": [1, 2],
    "individual_evaluation_records": len(records),
    "aggregation_note": (
        "Two-seed values are arithmetic averages of the two training-seed "
        "evaluation means. Reward standard deviations remain within-evaluation "
        "episode standard deviations and are not pooled across training seeds."
    ),
    "source_csv_sha256": source_hashes,
    "checkpoint_sha256": checkpoint_hashes,
}

manifest_path = OUTPUT.with_name(OUTPUT.name + "_manifest.json")
manifest_path.write_text(json.dumps(manifest, indent=2))

print("\n========== INDIVIDUAL TRAINING-SEED RESULTS ==========")
for r in records:
    print(
        f"{r['Fault']:7s} | {r['Policy']:19s} | "
        f"Training seed {r['Training Seed']} | "
        f"Reward {r['Reward Mean']:.3f} +/- {r['Reward Std (within evaluation)']:.3f} | "
        f"Steps {r['Steps Mean']:.2f} | "
        f"Falls {r['Falls']}/30 ({r['Fall Rate (%)']:.2f}%)"
    )

print("\n========== TWO-SEED SUMMARY ==========")
for fault in FAULTS:
    print(f"\n{fault.title()}")
    for r in summary:
        if r["Fault"].lower() == fault:
            print(
                f"{r['Policy']:19s} | "
                f"Reward {r['Reward Mean (average of seed means)']:.3f} | "
                f"Steps {r['Steps Mean (average of seed means)']:.2f} | "
                f"Fall rate {r['Fall Rate (%) (average across seeds)']:.2f}%"
            )

    ft = next(
        r for r in summary
        if r["Fault"].lower() == fault and r["Policy"] == "Fault-tolerant PPO"
    )
    print(
        f"FT improvement: reward {ft['Reward Improvement (%)']:+.2f}%, "
        f"steps {ft['Survival Steps Improvement (%)']:+.2f}%, "
        f"fall-rate difference "
        f"{ft['Fall Rate Difference (percentage points)']:+.2f} pp"
    )

print("\n========== OUTPUT FILES ==========")
print(individual_path)
print(summary_path)
print(manifest_path)
print("\nVALIDATION PASSED: 8 evaluation records, 4 checkpoints, 2 training seeds.")
