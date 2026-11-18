
import os
import sys
import argparse
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


from isaacgym import gymapi

import torch

from legged_gym.envs import *
from legged_gym.utils import get_args
from legged_gym.utils import task_registry

# ============================================================
# CONFIGURATION
# ============================================================

TASK_NAME = "a1"

EXPERIMENT_NAME = "a1_fault_tolerant_revision"
RUN_NAME = "Nov11_09-19-17_"
CHECKPOINT = 5000

HEADLESS = True

NUM_EPISODES = 100
MAX_STEPS = 1000

DEFAULT_SEED = 42

OUTPUT_DIR = Path(
    "fault_tolerant/paper_results"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FRAME_DIR = OUTPUT_DIR / "frames"


# A1 actuator mapping
LEG_JOINTS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "RL": [6, 7, 8],
    "RR": [9, 10, 11],
}


# Fault conditions
# Weak severity = remaining torque effectiveness.
# Noisy severity = noise standard deviation as a fraction
# of the actuator's physical torque limit.
FAULT_CONDITIONS = {
    "Healthy": ("healthy", 1.0),
    "Weak60": ("weak", 0.6),
    "Weak45": ("weak", 0.45),
    "Weak30": ("weak", 0.3),
    "Dead": ("dead", 0.0),
    "Stuck": ("stuck", 1.0),
    "Noisy": ("noisy", 0.05),
}


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Evaluate fault-tolerant A1 PPO policy"
)

parser.add_argument(
    "--fault",
    type=str,
    default=None,
    help="Evaluate one fault condition, e.g. Weak60"
)

parser.add_argument(
    "--leg",
    type=str,
    default="ALL",
    choices=["ALL", "FL", "FR", "RL", "RR"],
    help="Select the affected leg"
)

parser.add_argument(
    "--joint",
    type=int,
    default=None,
    choices=range(12),
    help="Evaluate one A1 actuator (0-11), instead of a complete leg"
)

parser.add_argument(
    "--seed",
    type=int,
    default=DEFAULT_SEED
)

parser.add_argument(
    "--episodes",
    type=int,
    default=NUM_EPISODES
)

parser.add_argument(
    "--run-name",
    type=str,
    default=None,
    help="Training run directory to load; defaults to the configured RUN_NAME"
)

args_cmd = parser.parse_args()

if args_cmd.run_name:
    RUN_NAME = args_cmd.run_name


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = args_cmd.seed

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# ISAAC GYM ARGUMENTS
# ============================================================

def create_isaac_args():

    # The evaluator has its own argparse options.
    # Hide those options from Isaac Gym's separate parser.
    original_argv = sys.argv[:]

    try:
        sys.argv = [original_argv[0]]
        args = get_args()
    finally:
        sys.argv = original_argv

    args.task = TASK_NAME
    args.headless = HEADLESS
    args.seed = SEED

    return args


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

def create_environment(args):

    env_cfg, train_cfg = task_registry.get_cfgs(
        name=TASK_NAME
    )

    # Explicitly apply the requested evaluation seed.
    env_cfg.seed = SEED
    train_cfg.seed = SEED
    args.seed = SEED

    env_cfg.env.num_envs = 1

    print("\nEvaluation configuration:")
    print("Environment seed:", env_cfg.seed)
    print("Training configuration seed:", train_cfg.seed)
    print("Evaluation environments:", env_cfg.env.num_envs)

    env, _ = task_registry.make_env(
        name=TASK_NAME,
        args=args,
        env_cfg=env_cfg
    )

    return env, train_cfg


# ============================================================
# LOAD POLICY
# ============================================================

def load_policy(env, train_cfg, args):

    train_cfg.runner.experiment_name = EXPERIMENT_NAME
    train_cfg.runner.resume = True
    train_cfg.runner.load_run = RUN_NAME
    train_cfg.runner.checkpoint = CHECKPOINT

    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=TASK_NAME,
        args=args,
        train_cfg=train_cfg
    )

    policy = runner.get_inference_policy(
        device=env.device
    )

    print("\nPolicy loaded successfully.")
    print("Experiment:", EXPERIMENT_NAME)
    print("Run:", RUN_NAME)
    print("Training run:", RUN_NAME)
    print("Checkpoint:", CHECKPOINT)

    return policy


# ============================================================
# EVALUATE ONE FAULT CONDITION ON ONE LEG
# ============================================================

def evaluate_fault(
    env,
    policy,
    fault_name,
    fault_type,
    severity,
    joints,
    leg_name,
    episodes
):

    # Configure fixed fault for evaluation.
    env.force_fault = True
    env.force_fault_type = fault_type
    env.force_fault_severity = severity
    env.force_fault_joints = joints

    print("\n" + "=" * 65)
    print("Fault condition :", fault_name)
    print("Affected leg    :", leg_name)
    print("Fault type      :", fault_type)
    print("Severity        :", severity)
    print("Joint indices   :", joints)
    print("=" * 65)

    rewards = []
    lengths = []

    falls = 0

    for ep in range(episodes):

        obs = env.reset()

        if isinstance(obs, tuple):
            obs = obs[0]

        # Verify that the requested fault was actually assigned.
        actual_type = env.fault_type[0]
        actual_joints = env.fault_joints[0].tolist()
        actual_severity = float(env.fault_severity[0].item())

        expected_joints = (
            [-1, -1, -1]
            if fault_type == "healthy"
            else [int(j) for j in joints]
        )

        # The environment stores exactly three joint slots.
        # Single-actuator evaluation uses -1 for unused slots.
        if fault_type != "healthy":
            expected_joints = expected_joints + [-1] * (
                3 - len(expected_joints)
            )

        if actual_type != fault_type:
            raise RuntimeError(
                f"Fault mismatch: expected {fault_type}, "
                f"received {actual_type}"
            )

        if actual_joints != expected_joints:
            raise RuntimeError(
                f"Joint mismatch: expected {expected_joints}, "
                f"received {actual_joints}"
            )

        if not np.isclose(actual_severity, severity):
            raise RuntimeError(
                f"Severity mismatch: expected {severity}, "
                f"received {actual_severity}"
            )

        if ep == 0:
            print(
                "VERIFIED APPLIED FAULT:",
                actual_type,
                "| joints:",
                actual_joints,
                "| severity:",
                actual_severity
            )

        total_reward = 0.0
        step_count = 0
        terminated_by_contact = False

        for step in range(MAX_STEPS):

            with torch.no_grad():
                actions = policy(obs)

            obs, _, reward, dones, _ = env.step(actions)

            if isinstance(reward, torch.Tensor):
                total_reward += float(reward[0].item())
            else:
                total_reward += float(reward[0])

            step_count += 1

            if isinstance(dones, torch.Tensor):
                done = bool(dones[0].item())
            else:
                done = bool(dones[0])

            if done:
                terminated_by_contact = True
                break

        rewards.append(total_reward)
        lengths.append(step_count)

        if terminated_by_contact:
            falls += 1

        if (ep + 1) % 10 == 0:
            print(
                f"Episode {ep + 1:3d}/{episodes} | "
                f"Reward: {total_reward:.3f} | "
                f"Steps: {step_count} | "
                f"Contact termination: {terminated_by_contact}"
            )

    reward_mean = float(np.mean(rewards))
    reward_std = float(np.std(rewards, ddof=1)) if episodes > 1 else 0.0
    steps_mean = float(np.mean(lengths))

    fall_rate = falls / episodes

    result = {
        "Fault": fault_name,
        "Leg": leg_name,
        "Joints": str(joints),
        "Fault Type": fault_type,
        "Severity": severity,
        "Reward Mean": reward_mean,
        "Reward Std": reward_std,
        "Steps Mean": steps_mean,
        "Falls": falls,
        "Fall Rate (%)": fall_rate * 100.0,
        "Episodes": episodes,
        "Seed": SEED,
    }

    print("\nRESULT")
    print(result)

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n==============================================")
    print("A1 FAULT-TOLERANT POLICY EVALUATION")
    print("==============================================")

    print("Seed:", SEED)
    print("Episodes per condition:", args_cmd.episodes)
    print("Maximum steps:", MAX_STEPS)
    print("Checkpoint:", CHECKPOINT)

    isaac_args = create_isaac_args()

    env, train_cfg = create_environment(isaac_args)

    policy = load_policy(
        env,
        train_cfg,
        isaac_args
    )

    # Select fault conditions.
    if args_cmd.fault is not None:

        fault_key = args_cmd.fault.strip().lower()

        fault_lookup = {
            name.lower(): name
            for name in FAULT_CONDITIONS
        }

        if fault_key not in fault_lookup:
            raise ValueError(
                f"Unknown fault '{args_cmd.fault}'. "
                f"Available: {list(FAULT_CONDITIONS.keys())}"
            )

        selected_faults = [
            fault_lookup[fault_key]
        ]

    else:
        selected_faults = list(
            FAULT_CONDITIONS.keys()
        )

    # Single-actuator evaluation requires one explicit fault condition.
    if args_cmd.joint is not None:
        if args_cmd.fault is None:
            raise ValueError(
                "--joint requires an explicit --fault, "
                "for example: --fault Dead --joint 0"
            )

        if selected_faults == ["Healthy"]:
            raise ValueError(
                "A single-joint evaluation cannot use the Healthy condition."
            )

    # Select affected legs.
    if args_cmd.leg == "ALL":
        selected_legs = list(
            LEG_JOINTS.keys()
        )
    else:
        selected_legs = [
            args_cmd.leg
        ]

    results = []

    for fault_name in selected_faults:

        fault_type, severity = (
            FAULT_CONDITIONS[fault_name]
        )

        if fault_type == "healthy":

            results.append(
                evaluate_fault(
                    env,
                    policy,
                    fault_name,
                    fault_type,
                    severity,
                    [-1, -1, -1],
                    "Healthy",
                    args_cmd.episodes
                )
            )

        elif args_cmd.joint is not None:

            # Evaluate exactly one actuator.
            joint_index = args_cmd.joint

            leg_name = next(
                leg
                for leg, indices in LEG_JOINTS.items()
                if joint_index in indices
            )

            results.append(
                evaluate_fault(
                    env,
                    policy,
                    fault_name,
                    fault_type,
                    severity,
                    [joint_index],
                    f"{leg_name}_J{joint_index}",
                    args_cmd.episodes
                )
            )

        else:

            # Existing complete-leg evaluation remains unchanged.
            for leg_name in selected_legs:

                joints = LEG_JOINTS[leg_name]

                results.append(
                    evaluate_fault(
                        env,
                        policy,
                        fault_name,
                        fault_type,
                        severity,
                        joints,
                        leg_name,
                        args_cmd.episodes
                    )
                )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    df = pd.DataFrame(results)

    fault_label = (
        args_cmd.fault.lower()
        if args_cmd.fault is not None
        else "all_faults"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    evaluation_target = (
        f"joint{args_cmd.joint}"
        if args_cmd.joint is not None
        else args_cmd.leg
    )

    output_file = OUTPUT_DIR / (
        f"evaluation_{EXPERIMENT_NAME}_{RUN_NAME.rstrip('_')}_"
        f"ckpt{CHECKPOINT}_{fault_label}_{evaluation_target}_"
        f"seed{SEED}_{args_cmd.episodes}ep_{timestamp}.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\n==============================================")
    print("EVALUATION COMPLETED")
    print("==============================================")

    print(df.to_string(index=False))

    print("\nSaved:", output_file)

    print("Evaluation process completed.")


if __name__ == "__main__":
    main()
