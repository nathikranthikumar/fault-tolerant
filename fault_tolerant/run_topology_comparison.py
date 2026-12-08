#!/usr/bin/env python3

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "fault_tolerant/evaluate_topology_comparison.py"

OUTPUT_DIR = ROOT / "fault_tolerant/paper_results/topology_comparison"
LOG_DIR = OUTPUT_DIR / "launcher_logs"
MANIFEST_PATH = OUTPUT_DIR / "completion_manifest.json"

EVALUATION_SEED = 42
EPISODES = 30
WINDOW_STEPS = 250
MAX_STEPS = 1100
CHECKPOINT = 5000

LEG_JOINTS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "RL": [6, 7, 8],
    "RR": [9, 10, 11],
}

INDEPENDENT_TRIPLES = [
    [0, 4, 8],
    [0, 5, 10],
    [1, 3, 11],
    [2, 6, 9],
]

POLICIES = [
    {
        "label": "CleanPPO_Seed1",
        "experiment": "a1_clean_ppo_baseline_revision",
        "run": "Nov12_14-53-43_",
    },
    {
        "label": "CleanPPO_Seed2",
        "experiment": "a1_clean_ppo_baseline_revision",
        "run": "Nov13_20-14-24_",
    },
    {
        "label": "LegGroupedFT_Seed1",
        "experiment": "a1_fault_tolerant_revision",
        "run": "Nov11_09-19-17_",
    },
    {
        "label": "LegGroupedFT_Seed2",
        "experiment": "a1_fault_tolerant_revision",
        "run": "Nov13_08-55-42_",
    },
    {
        "label": "IndependentJointPPO_Seed1",
        "experiment": "a1_independent_joint_ppo_ablation",
        "run": "Dec05_19-55-39_",
    },
    {
        "label": "IndependentJointPPO_Seed2",
        "experiment": "a1_independent_joint_ppo_ablation",
        "run": "Dec06_06-51-25_",
    },
]


def make_conditions():
    conditions = [
        {
            "fault": "Healthy",
            "target": "Healthy",
            "leg": None,
            "joints": None,
            "fault_type": "healthy",
            "severity": 1.0,
            "joint_string": "-1,-1,-1",
        }
    ]

    for fault, fault_type, severity in [
        ("Dead", "dead", 0.0),
        ("Weak30", "weak", 0.30),
    ]:
        for leg, joints in LEG_JOINTS.items():
            conditions.append({
                "fault": fault,
                "target": leg,
                "leg": leg,
                "joints": None,
                "fault_type": fault_type,
                "severity": severity,
                "joint_string": ",".join(map(str, joints)),
            })

        for joints in INDEPENDENT_TRIPLES:
            joints = sorted(joints)
            target = "J" + "-".join(map(str, joints))
            conditions.append({
                "fault": fault,
                "target": target,
                "leg": None,
                "joints": ",".join(map(str, joints)),
                "fault_type": fault_type,
                "severity": severity,
                "joint_string": ",".join(map(str, joints)),
            })

    return conditions


CONDITIONS = make_conditions()


def condition_key(policy, condition):
    return (
        f"{policy['label']}|{condition['fault']}|"
        f"{condition['target']}|seed{EVALUATION_SEED}"
    )


def expected_stem_prefix(policy, condition):
    return (
        f"{policy['label']}_{condition['fault']}_"
        f"{condition['target']}_seed{EVALUATION_SEED}_"
    )


def read_csv(path):
    return pd.read_csv(path)


def close_enough(series, expected):
    values = pd.to_numeric(series, errors="coerce").to_numpy()
    return np.all(np.isfinite(values)) and np.all(
        np.isclose(values, expected, atol=1e-5, rtol=0)
    )


def validate_result(episode_path, summary_path, policy, condition):
    """Return (valid, reason); validate content, not just filenames."""

    if not episode_path.is_file():
        return False, "episode CSV missing"

    if not summary_path.is_file():
        return False, "summary CSV missing"

    try:
        episodes = read_csv(episode_path)
        summaries = read_csv(summary_path)
    except Exception as exc:
        return False, f"CSV read error: {exc}"

    if len(episodes) != EPISODES:
        return False, f"expected {EPISODES} episodes, found {len(episodes)}"

    if len(summaries) != 1:
        return False, f"expected one summary row, found {len(summaries)}"

    required_episode_columns = [
        "policy", "experiment_name", "run_name", "checkpoint",
        "fault", "fault_type", "severity", "target", "joints",
        "evaluation_seed", "episode",
    ]

    missing = [c for c in required_episode_columns if c not in episodes.columns]
    if missing:
        return False, f"episode CSV missing columns: {missing}"

    required_summary_columns = [
        "policy", "experiment_name", "run_name", "checkpoint",
        "fault", "target", "joints", "evaluation_seed", "episodes",
    ]

    missing = [c for c in required_summary_columns if c not in summaries.columns]
    if missing:
        return False, f"summary CSV missing columns: {missing}"

    expected_values = {
        "policy": policy["label"],
        "experiment_name": policy["experiment"],
        "run_name": policy["run"],
        "fault": condition["fault"],
        "fault_type": condition["fault_type"],
        "target": condition["target"],
        "joints": condition["joint_string"],
        "evaluation_seed": EVALUATION_SEED,
        "checkpoint": CHECKPOINT,
    }

    for column, expected in expected_values.items():
        if not (episodes[column].astype(str) == str(expected)).all():
            return False, f"episode CSV mismatch in {column}"

    if not close_enough(episodes["severity"], condition["severity"]):
        return False, "episode CSV severity mismatch"

    summary = summaries.iloc[0]

    summary_expected = {
        "policy": policy["label"],
        "experiment_name": policy["experiment"],
        "run_name": policy["run"],
        "checkpoint": CHECKPOINT,
        "fault": condition["fault"],
        "target": condition["target"],
        "joints": condition["joint_string"],
        "evaluation_seed": EVALUATION_SEED,
        "episodes": EPISODES,
    }

    for column, expected in summary_expected.items():
        if str(summary[column]) != str(expected):
            return False, f"summary CSV mismatch in {column}"

    episode_numbers = pd.to_numeric(episodes["episode"], errors="coerce")
    if episode_numbers.isna().any() or episode_numbers.nunique() != EPISODES:
        return False, "episode numbers are missing or duplicated"

    return True, "valid"


def find_valid_existing_result(policy, condition):
    prefix = expected_stem_prefix(policy, condition)

    candidates = sorted(
        OUTPUT_DIR.glob(prefix + "*_episodes.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for episode_path in candidates:
        stem = episode_path.name[:-len("_episodes.csv")]
        summary_path = OUTPUT_DIR / f"{stem}_summary.csv"

        valid, reason = validate_result(
            episode_path, summary_path, policy, condition
        )

        if valid:
            return episode_path, summary_path

        print(f"  Ignoring invalid existing result: {episode_path.name}")
        print(f"    Reason: {reason}")

    return None


def load_manifest():
    if not MANIFEST_PATH.exists():
        return {
            "created": datetime.now().isoformat(timespec="seconds"),
            "updated": None,
            "configuration": {
                "evaluation_seed": EVALUATION_SEED,
                "episodes": EPISODES,
                "window_steps": WINDOW_STEPS,
                "max_steps": MAX_STEPS,
                "checkpoint": CHECKPOINT,
            },
            "completed": {},
        }

    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    expected_config = {
        "evaluation_seed": EVALUATION_SEED,
        "episodes": EPISODES,
        "window_steps": WINDOW_STEPS,
        "max_steps": MAX_STEPS,
        "checkpoint": CHECKPOINT,
    }

    if manifest.get("configuration") != expected_config:
        raise RuntimeError(
            "Manifest configuration differs from this launcher. "
            "Do not mix evaluation configurations in one manifest."
        )

    return manifest


def save_manifest(manifest):
    manifest["updated"] = datetime.now().isoformat(timespec="seconds")
    temporary = MANIFEST_PATH.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    temporary.replace(MANIFEST_PATH)


def build_command(policy, condition):
    command = [
        sys.executable,
        str(EVALUATOR),
        "--experiment-name", policy["experiment"],
        "--run-name", policy["run"],
        "--policy-label", policy["label"],
        "--checkpoint", str(CHECKPOINT),
        "--fault", condition["fault"],
        "--seed", str(EVALUATION_SEED),
        "--episodes", str(EPISODES),
        "--window-steps", str(WINDOW_STEPS),
        "--max-steps", str(MAX_STEPS),
    ]

    if condition["leg"] is not None:
        command.extend(["--leg", condition["leg"]])

    if condition["joints"] is not None:
        command.extend(["--joints", condition["joints"]])

    return command


def main():
    parser = argparse.ArgumentParser(
        description="Sequential, resumable topology-comparison evaluation."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned evaluations without launching them.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not EVALUATOR.is_file():
        raise FileNotFoundError(f"Evaluator not found: {EVALUATOR}")

    manifest = load_manifest()

    total = len(POLICIES) * len(CONDITIONS)
    completed_this_session = 0
    skipped_existing = 0

    print("=" * 72)
    print("TOPOLOGY COMPARISON EVALUATION")
    print("=" * 72)
    print(f"Policies:             {len(POLICIES)}")
    print(f"Conditions/policy:    {len(CONDITIONS)}")
    print(f"Total condition runs: {total}")
    print(f"Episodes/condition:   {EPISODES}")
    print(f"Total episodes:       {total * EPISODES}")
    print(f"Evaluation seed:      {EVALUATION_SEED}")
    print(f"Tracking window:      {WINDOW_STEPS}")
    print(f"Maximum steps:        {MAX_STEPS}")
    print(f"Checkpoint:           {CHECKPOINT}")
    print(f"Output:               {OUTPUT_DIR}")
    print(f"Manifest:             {MANIFEST_PATH}")
    print("=" * 72)

    for policy in POLICIES:
        print(f"\n######## POLICY: {policy['label']} ########")
        print(f"Experiment: {policy['experiment']}")
        print(f"Run:        {policy['run']}")

        for condition in CONDITIONS:
            key = condition_key(policy, condition)

            existing = find_valid_existing_result(policy, condition)

            if existing is not None:
                episode_path, summary_path = existing

                manifest["completed"][key] = {
                    "status": "complete",
                    "policy": policy["label"],
                    "fault": condition["fault"],
                    "target": condition["target"],
                    "episodes": EPISODES,
                    "episode_csv": str(episode_path.relative_to(ROOT)),
                    "summary_csv": str(summary_path.relative_to(ROOT)),
                    "validated_at": datetime.now().isoformat(timespec="seconds"),
                    "source": "validated_existing_result",
                }
                save_manifest(manifest)

                skipped_existing += 1
                print(f"\n[SKIP - VALID RESULT] {key}")
                continue

            command = build_command(policy, condition)
            log_name = (
                f"{policy['label']}__{condition['fault']}__"
                f"{condition['target']}.log"
            )
            log_path = LOG_DIR / log_name

            print(f"\n[RUN] {key}")
            print("Command:")
            print(" ".join(command))
            print(f"Log: {log_path}")

            if args.dry_run:
                continue

            env = os.environ.copy()
            conda_prefix = env.get("CONDA_PREFIX")
            if conda_prefix:
                conda_lib = str(Path(conda_prefix) / "lib")
                existing_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = (
                    conda_lib + (":" + existing_ld if existing_ld else "")
                )

            started = datetime.now().isoformat(timespec="seconds")

            with log_path.open("w", encoding="utf-8") as log_file:
                log_file.write(f"Started: {started}\n")
                log_file.write("Command: " + " ".join(command) + "\n\n")
                log_file.flush()

                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

            if result.returncode != 0:
                manifest["completed"][key] = {
                    "status": "failed",
                    "return_code": result.returncode,
                    "log": str(log_path.relative_to(ROOT)),
                    "started": started,
                    "failed_at": datetime.now().isoformat(timespec="seconds"),
                }
                save_manifest(manifest)

                print(f"\n[FAILED] Return code: {result.returncode}")
                print(f"Inspect log: {log_path}")
                print("Launcher stopped. Correct the issue and rerun it.")
                return 1

            existing = find_valid_existing_result(policy, condition)

            if existing is None:
                manifest["completed"][key] = {
                    "status": "invalid_output",
                    "log": str(log_path.relative_to(ROOT)),
                    "started": started,
                    "finished": datetime.now().isoformat(timespec="seconds"),
                }
                save_manifest(manifest)

                print("\n[ERROR] Evaluator exited successfully, but no valid")
                print("30-episode result pair was found.")
                print(f"Inspect log: {log_path}")
                print("Launcher stopped to prevent a false completion record.")
                return 2

            episode_path, summary_path = existing

            manifest["completed"][key] = {
                "status": "complete",
                "policy": policy["label"],
                "fault": condition["fault"],
                "target": condition["target"],
                "episodes": EPISODES,
                "episode_csv": str(episode_path.relative_to(ROOT)),
                "summary_csv": str(summary_path.relative_to(ROOT)),
                "log": str(log_path.relative_to(ROOT)),
                "started": started,
                "validated_at": datetime.now().isoformat(timespec="seconds"),
                "source": "newly_evaluated",
            }
            save_manifest(manifest)

            completed_this_session += 1
            print(f"[COMPLETE] {key}")
            print(f"  Episodes: {episode_path.name}")
            print(f"  Summary:  {summary_path.name}")

    print("\n" + "=" * 72)
    print("LAUNCHER FINISHED")
    print(f"Valid existing conditions reused: {skipped_existing}")
    print(f"New conditions completed:          {completed_this_session}")
    print(f"Expected total conditions:         {total}")
    print(f"Manifest: {MANIFEST_PATH}")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
