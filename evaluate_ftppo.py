import os

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry

import torch
import numpy as np
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

RUN_NAME = "May23_16-27-22_"
CHECKPOINT = 1050
# ---------------------------------------------------------
# CHANGE THESE FOR EACH TEST
# ---------------------------------------------------------

SEVERITY_NAME = "Locked"
SEVERITY_VALUE = 0.0

# Healthy = 1.0
# Mild    = 0.7
# Severe  = 0.2
# Locked  = 0.0

# =========================================================
# MODIFY FAULT SEVERITY
# =========================================================

FAULT_FILE = os.path.expanduser(
    "~/legged_gym/legged_gym/envs/base/legged_robot.py"
)

def set_fault_severity(severity):

    with open(FAULT_FILE, "r") as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:

        if "FAULT_SEVERITY =" in line:
            line = f"FAULT_SEVERITY = {severity}\n"

        new_lines.append(line)

    with open(FAULT_FILE, "w") as f:
        f.writelines(new_lines)

# =========================================================
# APPLY SEVERITY
# =========================================================

set_fault_severity(SEVERITY_VALUE)

# =========================================================
# LOAD ENVIRONMENT
# =========================================================

args = get_args()

args.task = "a1"
args.load_run = RUN_NAME
args.checkpoint = CHECKPOINT
args.headless = True

env, env_cfg = task_registry.make_env(
    name=args.task,
    args=args
)

ppo_runner, train_cfg = task_registry.make_alg_runner(
    env=env,
    name=args.task,
    args=args
)

policy = ppo_runner.get_inference_policy(
    device=env.device
)

obs = env.get_observations()

# =========================================================
# EVALUATION
# =========================================================

EPISODE_LENGTH = 2000

rewards = []
tracking_errors = []

alive_steps = 0

for i in range(EPISODE_LENGTH):

    with torch.no_grad():
        actions = policy(obs)

    obs, _, rews, dones, infos = env.step(actions)

    # -----------------------------------------------------
    # Reward
    # -----------------------------------------------------

    rewards.append(rews.mean().item())

    # -----------------------------------------------------
    # Velocity Tracking Error
    # -----------------------------------------------------

    commanded_vel = env.commands[:, 0]
    actual_vel = env.base_lin_vel[:, 0]

    error = torch.abs(commanded_vel - actual_vel)

    tracking_errors.append(
        error.mean().item()
    )

    # -----------------------------------------------------
    # Survival
    # -----------------------------------------------------

    if dones.sum() == 0:
        alive_steps += 1

# =========================================================
# FINAL METRICS
# =========================================================

mean_reward = np.mean(rewards)

survival_time = alive_steps * env.dt

mean_tracking_error = np.mean(tracking_errors)

recovery_rate = max(
    0,
    100 - mean_tracking_error * 100
)

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n========================================")
print(f"Evaluating {SEVERITY_NAME}")
print("========================================")

print(f"\nReward: {mean_reward:.2f}")
print(f"Survival: {survival_time:.2f}")
print(f"Tracking Error: {mean_tracking_error:.3f}")
print(f"Recovery Rate: {recovery_rate:.1f}%")

# =========================================================
# SAVE CSV
# =========================================================

df = pd.DataFrame({
    "Severity": [SEVERITY_NAME],
    "Reward": [round(mean_reward, 2)],
    "Survival": [round(survival_time, 2)],
    "TrackingError": [round(mean_tracking_error, 3)],
    "RecoveryRate": [round(recovery_rate, 1)]
})

csv_name = f"{RUN_NAME}_{SEVERITY_NAME}.csv"

df.to_csv(csv_name, index=False)

print(f"\nSaved results to: {csv_name}")
