import argparse
import random
from datetime import datetime
from pathlib import Path
import sys

# Isaac Gym must be imported before torch.
from isaacgym.torch_utils import *

import torch
import numpy as np
import pandas as pd

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry


TASK_NAME = "a1"
OUTPUT_DIR = Path("fault_tolerant/paper_results/topology_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LEG_JOINTS = {
    "FL": [0, 1, 2],
    "FR": [3, 4, 5],
    "RL": [6, 7, 8],
    "RR": [9, 10, 11],
}

FAULTS = {
    "Healthy": ("healthy", 1.0),
    "Dead": ("dead", 0.0),
    "Weak30": ("weak", 0.30),
}

parser = argparse.ArgumentParser()

parser.add_argument("--experiment-name", required=True)
parser.add_argument("--run-name", required=True)
parser.add_argument("--policy-label", required=True)
parser.add_argument("--checkpoint", type=int, default=5000)

parser.add_argument(
    "--fault",
    required=True,
    choices=["Healthy", "Dead", "Weak30"],
)

target_group = parser.add_mutually_exclusive_group()
target_group.add_argument(
    "--leg",
    choices=["FL", "FR", "RL", "RR"],
)
target_group.add_argument(
    "--joints",
    type=str,
    help="Three comma-separated joint indices, e.g. 0,4,8",
)

parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--episodes", type=int, default=30)
parser.add_argument("--window-steps", type=int, default=250)
parser.add_argument("--max-steps", type=int, default=1000)

args_cmd = parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_target():
    if args_cmd.fault == "Healthy":
        if args_cmd.leg is not None or args_cmd.joints is not None:
            raise ValueError(
                "Healthy evaluation must not specify --leg or --joints."
            )
        return [-1, -1, -1], "Healthy"

    if args_cmd.leg is not None:
        return LEG_JOINTS[args_cmd.leg], args_cmd.leg

    if args_cmd.joints is None:
        raise ValueError(
            "A non-healthy condition requires --leg or --joints."
        )

    joints = [int(x.strip()) for x in args_cmd.joints.split(",")]

    if len(joints) != 3:
        raise ValueError("--joints must contain exactly three indices.")

    if len(set(joints)) != 3:
        raise ValueError("--joints must contain three unique indices.")

    if any(j < 0 or j >= 12 for j in joints):
        raise ValueError("Joint indices must be between 0 and 11.")

    joints = sorted(joints)

    if any(joints == sorted(v) for v in LEG_JOINTS.values()):
        raise ValueError(
            "This is a complete-leg combination. Use --leg instead."
        )

    return joints, "J" + "-".join(map(str, joints))


def create_isaac_args():
    original_argv = sys.argv[:]

    try:
        sys.argv = [original_argv[0]]
        isaac_args = get_args()
    finally:
        sys.argv = original_argv

    isaac_args.task = TASK_NAME
    isaac_args.headless = True
    isaac_args.seed = args_cmd.seed

    return isaac_args


def create_environment(isaac_args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=TASK_NAME)

    env_cfg.seed = args_cmd.seed
    train_cfg.seed = args_cmd.seed
    env_cfg.env.num_envs = 1

    env, _ = task_registry.make_env(
        name=TASK_NAME,
        args=isaac_args,
        env_cfg=env_cfg,
    )

    train_cfg.runner.experiment_name = args_cmd.experiment_name
    train_cfg.runner.resume = True
    train_cfg.runner.load_run = args_cmd.run_name
    train_cfg.runner.checkpoint = args_cmd.checkpoint

    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=TASK_NAME,
        args=isaac_args,
        train_cfg=train_cfg,
    )

    policy = runner.get_inference_policy(device=env.device)

    return env, policy


def scalar(value):
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].item()
    if isinstance(value, (list, tuple, np.ndarray)):
        return value[0]
    return value


def bool_value(value):
    if value is None:
        return False
    return bool(scalar(value))


def evaluate(env, policy, joints, target_label):
    fault_type, severity = FAULTS[args_cmd.fault]

    env.force_fault = True
    env.force_fault_type = fault_type
    env.force_fault_severity = severity
    env.force_fault_joints = joints

    rows = []

    print("\nPolicy:", args_cmd.policy_label)
    print("Experiment:", args_cmd.experiment_name)
    print("Run:", args_cmd.run_name)
    print("Checkpoint:", args_cmd.checkpoint)
    print("Fault:", args_cmd.fault)
    print("Target:", target_label)
    print("Joints:", joints)
    print("Episodes:", args_cmd.episodes)
    print("Tracking window:", args_cmd.window_steps)

    for ep in range(args_cmd.episodes):
        # Use the same episode-seed sequence for every policy/condition.
        episode_seed = args_cmd.seed + ep
        seed_everything(episode_seed)

        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        actual_type = env.fault_type[0]
        actual_joints = [
            int(x) for x in env.fault_joints[0].tolist()
        ]
        actual_severity = float(env.fault_severity[0].item())

        expected_joints = (
            [-1, -1, -1]
            if fault_type == "healthy"
            else joints + [-1] * (3 - len(joints))
        )

        if actual_type != fault_type:
            raise RuntimeError(
                f"Applied fault mismatch: {actual_type} != {fault_type}"
            )

        if actual_joints != expected_joints:
            raise RuntimeError(
                f"Applied joints mismatch: {actual_joints} != "
                f"{expected_joints}"
            )

        if not np.isclose(actual_severity, severity):
            raise RuntimeError(
                f"Applied severity mismatch: {actual_severity} != {severity}"
            )

        episode_reward = 0.0
        step_count = 0
        terminated = False
        timeout = False

        vx_errors = []
        vy_errors = []
        yaw_errors = []

        for step in range(args_cmd.max_steps):
            with torch.no_grad():
                actions = policy(obs)

            # Read the command before advancing the simulator.
            command_vx = float(env.commands[0, 0].item())
            command_vy = float(env.commands[0, 1].item())
            command_yaw = float(env.commands[0, 2].item())

            obs, _, reward, dones, infos = env.step(actions)

            episode_reward += float(scalar(reward))
            step_count += 1

            done = bool_value(dones)

            # Isaac Gym's legged-gym environment normally reports
            # timeouts through infos["time_outs"].
            timeout_value = None
            if isinstance(infos, dict):
                timeout_value = infos.get("time_outs")

            if timeout_value is None and hasattr(env, "time_out_buf"):
                timeout_value = env.time_out_buf

            this_timeout = bool_value(timeout_value) if done else False

            if done:
                timeout = this_timeout
                terminated = not this_timeout
                break

            # Do not include the terminal/reset state in tracking RMSE.
            actual_vx = float(env.base_lin_vel[0, 0].item())
            actual_vy = float(env.base_lin_vel[0, 1].item())
            actual_yaw = float(env.base_ang_vel[0, 2].item())

            vx_errors.append(command_vx - actual_vx)
            vy_errors.append(command_vy - actual_vy)
            yaw_errors.append(command_yaw - actual_yaw)

        # The episode may continue beyond the fixed tracking window.
        # Use exactly the first window_steps valid, nonterminal samples.
        survived_window = (
            len(vx_errors) >= args_cmd.window_steps
        )

        if survived_window:
            vx_window = np.asarray(
                vx_errors[:args_cmd.window_steps], dtype=np.float64
            )
            vy_window = np.asarray(
                vy_errors[:args_cmd.window_steps], dtype=np.float64
            )
            yaw_window = np.asarray(
                yaw_errors[:args_cmd.window_steps], dtype=np.float64
            )

            forward_rmse = float(np.sqrt(np.mean(vx_window ** 2)))
            lateral_rmse = float(np.sqrt(np.mean(vy_window ** 2)))
            yaw_rmse = float(np.sqrt(np.mean(yaw_window ** 2)))

            planar_rmse = float(
                np.sqrt(np.mean(vx_window ** 2 + vy_window ** 2))
            )
        else:
            forward_rmse = np.nan
            lateral_rmse = np.nan
            yaw_rmse = np.nan
            planar_rmse = np.nan
        evaluation_horizon_reached = (
            not terminated
            and not timeout
            and step_count >= args_cmd.max_steps
        )
        rows.append({
            "policy": args_cmd.policy_label,
            "experiment_name": args_cmd.experiment_name,
            "run_name": args_cmd.run_name,
            "checkpoint": args_cmd.checkpoint,
            "fault": args_cmd.fault,
            "fault_type": fault_type,
            "severity": severity,
            "target": target_label,
            "joints": ",".join(map(str, joints)),
            "evaluation_seed": args_cmd.seed,
            "episode": ep + 1,
            "episode_seed": episode_seed,
            "episode_reward": episode_reward,
            "episode_steps": step_count,
            "terminated": terminated,
            "timeout": timeout,
            "fall": terminated,
            "evaluation_horizon_reached": evaluation_horizon_reached,
            "survived_window": survived_window,
            "window_steps": args_cmd.window_steps,
            "forward_rmse": forward_rmse,
            "lateral_rmse": lateral_rmse,
            "planar_rmse": planar_rmse,
            "yaw_rmse": yaw_rmse,
            "tracking_samples": len(vx_errors),
        })

        print(
            f"Episode {ep + 1:02d}/{args_cmd.episodes} | "
            f"steps={step_count:4d} | "
            f"fall={terminated} | "
            f"timeout={timeout} | "
            f"horizon={evaluation_horizon_reached} | "
            f"window={survived_window} | "
            f"reward={episode_reward:.3f}"
        )

    return pd.DataFrame(rows)


def main():
    if args_cmd.episodes < 2:
        raise ValueError("Use at least two episodes for evaluation.")

    if args_cmd.window_steps <= 0:
        raise ValueError("--window-steps must be positive.")

    if args_cmd.max_steps < args_cmd.window_steps:
        raise ValueError(
            "--max-steps must be at least --window-steps."
        )

    seed_everything(args_cmd.seed)

    joints, target_label = parse_target()
    isaac_args = create_isaac_args()

    env, policy = create_environment(isaac_args)

    try:
        episodes_df = evaluate(
            env,
            policy,
            joints,
            target_label,
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = (
            f"{args_cmd.policy_label}_{args_cmd.fault}_"
            f"{target_label}_seed{args_cmd.seed}_{timestamp}"
        )

        episode_path = OUTPUT_DIR / f"{stem}_episodes.csv"
        summary_path = OUTPUT_DIR / f"{stem}_summary.csv"

        episodes_df.to_csv(episode_path, index=False)

        summary = {
            "policy": args_cmd.policy_label,
            "experiment_name": args_cmd.experiment_name,
            "run_name": args_cmd.run_name,
            "checkpoint": args_cmd.checkpoint,
            "fault": args_cmd.fault,
            "target": target_label,
            "joints": ",".join(map(str, joints)),
            "evaluation_seed": args_cmd.seed,
            "episodes": len(episodes_df),
            "reward_mean": episodes_df["episode_reward"].mean(),
            "reward_std": episodes_df["episode_reward"].std(ddof=1),
            "steps_mean": episodes_df["episode_steps"].mean(),
            "fall_count": int(episodes_df["fall"].sum()),
            "fall_rate_pct": 100.0 * episodes_df["fall"].mean(),
            "timeout_count": int(episodes_df["timeout"].sum()),
            "timeout_rate_pct": 100.0 * episodes_df["timeout"].mean(),
            "evaluation_horizon_count": int(
                episodes_df["evaluation_horizon_reached"].sum()
            ),
            "window_survivors": int(
                episodes_df["survived_window"].sum()
            ),
            "window_survival_pct": (
                100.0 * episodes_df["survived_window"].mean()
            ),
            "forward_rmse_mean": episodes_df["forward_rmse"].mean(),
            "lateral_rmse_mean": episodes_df["lateral_rmse"].mean(),
            "planar_rmse_mean": episodes_df["planar_rmse"].mean(),
            "yaw_rmse_mean": episodes_df["yaw_rmse"].mean(),
            "tracking_window_steps": args_cmd.window_steps,
        }

        pd.DataFrame([summary]).to_csv(summary_path, index=False)

        print("\nEvaluation saved:")
        print(episode_path)
        print(summary_path)
        print("\nSummary:")
        print(pd.DataFrame([summary]).to_string(index=False))

    finally:
        if hasattr(env, "destroy"):
            env.destroy()


if __name__ == "__main__":
    main()
