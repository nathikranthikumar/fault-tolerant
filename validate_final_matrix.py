from pathlib import Path
from collections import Counter
import csv
import math
import re
import sys

ROOT = Path("fault_tolerant/paper_results")

EXPECTED_RUNS = {
    "fault_tolerant": {
        "Nov11_09-19-17",
        "Nov13_08-55-42",
    },
    "clean_ppo_baseline": {
        "Nov12_14-53-43",
        "Nov13_20-14-24",
    },
}

EXPECTED_FAULTS = {"dead", "weak30", "weak45"}
EXPECTED_JOINTS = set(range(12))

EXPECTED_SEVERITY = {
    "dead": 0.0,
    "weak30": 0.3,
    "weak45": 0.45,
}

EXPECTED_FAULT_TYPE = {
    "dead": "dead",
    "weak30": "weak",
    "weak45": "weak",
}

EXPECTED_FAULT_LABEL = {
    "dead": "Dead",
    "weak30": "Weak30",
    "weak45": "Weak45",
}

LEG_NAMES = ["FL", "FR", "RL", "RR"]

FILENAME_PATTERN = re.compile(
    r"^evaluation_a1_"
    r"(fault_tolerant|clean_ppo_baseline)_revision_"
    r"(Nov\d+_\d+-\d+-\d+)_ckpt5000_"
    r"(dead|weak30|weak45)_joint(\d+)_"
    r"seed42_30ep_.*\.csv$"
)

REQUIRED_COLUMNS = {
    "Fault",
    "Leg",
    "Joints",
    "Fault Type",
    "Severity",
    "Reward Mean",
    "Reward Std",
    "Steps Mean",
    "Falls",
    "Fall Rate (%)",
    "Episodes",
    "Seed",
}


def add_error(errors, filename, message):
    errors.append(f"{filename}: {message}")


def number(row, column, filename, errors):
    try:
        value = float(row[column])
        if not math.isfinite(value):
            raise ValueError("value is not finite")
        return value
    except (KeyError, TypeError, ValueError) as exc:
        add_error(errors, filename, f"invalid {column}: {exc}")
        return None


def validate_file(path, policy, run, fault, joint, errors):
    try:
        with path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or [])
            rows = list(reader)

        missing = REQUIRED_COLUMNS - columns
        if missing:
            add_error(errors, path.name, f"missing columns: {sorted(missing)}")
            return

        if len(rows) != 1:
            add_error(
                errors, path.name,
                f"expected one summary row, found {len(rows)}"
            )
            return

        row = rows[0]

        # Individual actuator mapping: one actuator per evaluation file.
        expected_leg = f"{LEG_NAMES[joint // 3]}_J{joint}"
        expected_joints = [joint]

        if row["Leg"].strip() != expected_leg:
            add_error(
                errors, path.name,
                f"Leg={row['Leg']!r}; expected {expected_leg!r}"
            )

        try:
            actual_joints = [
                int(x.strip())
                for x in row["Joints"].strip().strip("[]").split(",")
                if x.strip()
            ]
            if actual_joints != expected_joints:
                add_error(
                    errors, path.name,
                    f"Joints={actual_joints}; expected {expected_joints}"
                )
        except (TypeError, ValueError):
            add_error(errors, path.name, "could not parse Joints field")

        expected_label = EXPECTED_FAULT_LABEL[fault]
        if row["Fault"].strip().lower() != expected_label.lower():
            add_error(
                errors, path.name,
                f"Fault={row['Fault']!r}; expected {expected_label!r}"
            )

        expected_type = EXPECTED_FAULT_TYPE[fault]
        if row["Fault Type"].strip().lower() != expected_type:
            add_error(
                errors, path.name,
                f"Fault Type={row['Fault Type']!r}; expected {expected_type!r}"
            )

        severity = number(row, "Severity", path.name, errors)
        if severity is not None:
            expected = EXPECTED_SEVERITY[fault]
            if abs(severity - expected) > 1e-9:
                add_error(
                    errors, path.name,
                    f"Severity={severity}; expected {expected}"
                )

        episodes = number(row, "Episodes", path.name, errors)
        if episodes is not None and episodes != 30:
            add_error(
                errors, path.name,
                f"Episodes={episodes}; expected 30"
            )

        seed = number(row, "Seed", path.name, errors)
        if seed is not None and seed != 42:
            add_error(
                errors, path.name,
                f"Seed={seed}; expected 42"
            )

        reward_mean = number(row, "Reward Mean", path.name, errors)
        reward_std = number(row, "Reward Std", path.name, errors)
        steps_mean = number(row, "Steps Mean", path.name, errors)
        falls = number(row, "Falls", path.name, errors)
        fall_rate = number(row, "Fall Rate (%)", path.name, errors)

        if reward_std is not None and reward_std < 0:
            add_error(errors, path.name, "Reward Std cannot be negative")

        if steps_mean is not None and not 0 <= steps_mean <= 1000:
            add_error(
                errors, path.name,
                f"Steps Mean outside expected range: {steps_mean}"
            )

        if falls is not None:
            if not falls.is_integer():
                add_error(errors, path.name, "Falls must be an integer")
            elif not 0 <= falls <= 30:
                add_error(
                    errors, path.name,
                    f"Falls outside [0, 30]: {falls}"
                )

        if falls is not None and fall_rate is not None:
            expected_rate = falls / 30.0 * 100.0
            if abs(fall_rate - expected_rate) > 0.011:
                add_error(
                    errors, path.name,
                    f"Fall Rate={fall_rate}; expected {expected_rate}"
                )

    except Exception as exc:
        add_error(
            errors, path.name,
            f"{type(exc).__name__}: {exc}"
        )


def main():
    if not ROOT.is_dir():
        print("ERROR: results directory not found:", ROOT)
        return 1

    files = sorted(ROOT.glob("*.csv"))
    selected = []
    extras = []
    errors = []

    seen = set()
    counts = Counter()

    for path in files:
        match = FILENAME_PATTERN.fullmatch(path.name)

        if match is None:
            extras.append(path)
            continue

        policy, run, fault, joint_text = match.groups()
        joint = int(joint_text)

        selected.append(path)

        key = (policy, run, fault, joint)

        if key in seen:
            add_error(errors, path.name, "duplicate evaluation condition")

        seen.add(key)
        counts[(policy, fault)] += 1

        if run not in EXPECTED_RUNS[policy]:
            add_error(errors, path.name, f"unexpected training run: {run}")

        if joint not in EXPECTED_JOINTS:
            add_error(errors, path.name, f"invalid joint index: {joint}")
            continue

        validate_file(path, policy, run, fault, joint, errors)

    expected = {
        (policy, run, fault, joint)
        for policy, runs in EXPECTED_RUNS.items()
        for run in runs
        for fault in EXPECTED_FAULTS
        for joint in EXPECTED_JOINTS
    }

    missing = sorted(expected - seen)
    unexpected = sorted(seen - expected)

    print("========== INPUT ==========")
    print("Directory:", ROOT.resolve())
    print("Total CSV files:", len(files))
    print("Selected final 30-episode files:", len(selected))
    print("Other/historical/summary files:", len(extras))

    print("\n========== MATRIX ==========")
    print("Expected conditions:", len(expected))
    print("Found unique conditions:", len(seen))
    print("Missing conditions:", len(missing))
    print("Unexpected conditions:", len(unexpected))

    print("\n========== POLICY / FAULT COUNTS ==========")
    for policy in sorted(EXPECTED_RUNS):
        for fault in sorted(EXPECTED_FAULTS):
            print(
                f"{policy:22s} {fault:8s}: "
                f"{counts[(policy, fault)]} files"
            )

    print("\n========== TRAINING RUN COUNTS ==========")
    for policy, runs in sorted(EXPECTED_RUNS.items()):
        for run in sorted(runs):
            run_count = sum(
                1 for p, r, f, j in seen
                if p == policy and r == run
            )
            print(f"{policy:22s} {run}: {run_count} files")

    if missing:
        print("\n========== MISSING CONDITIONS ==========")
        for item in missing:
            print(item)

    if unexpected:
        print("\n========== UNEXPECTED CONDITIONS ==========")
        for item in unexpected:
            print(item)

    print("\n========== VALIDATION ERRORS ==========")
    if errors:
        for error in errors:
            print("FAIL:", error)
    else:
        print("None")

    expected_counts_ok = all(
        counts[(policy, fault)] == 24
        for policy in EXPECTED_RUNS
        for fault in EXPECTED_FAULTS
    )

    passed = (
        len(selected) == 144
        and len(seen) == 144
        and not missing
        and not unexpected
        and not errors
        and expected_counts_ok
    )

    print("\n========== FINAL RESULT ==========")
    if passed:
        print("PASS")
        print("144 individual-actuator conditions validated.")
        print("30 episodes per condition.")
        print("Total evaluation episodes: 4,320")
    else:
        print("NOT PASSED")
        print("Do not regenerate manuscript tables yet.")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
