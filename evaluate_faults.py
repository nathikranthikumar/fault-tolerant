import os

# -----------------------------------
# WSL + GPU SETTINGS
# -----------------------------------

os.environ["GALLIUM_DRIVER"] = "d3d12"
os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "d3d12"
os.environ["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["MPLBACKEND"] = "Agg"

# -----------------------------------
# IMPORTANT:
# IMPORT ISAACGYM FIRST
# -----------------------------------

from isaacgym import gymapi
from isaacgym import gymtorch

# -----------------------------------
# THEN IMPORT TORCH
# -----------------------------------

import torch
import numpy as np

# -----------------------------------
# LEGGED GYM IMPORTS
# -----------------------------------

from legged_gym.envs import *
from legged_gym.utils import task_registry, get_args

# ==========================================================
# CONFIGURATION
# ==========================================================

TASK_NAME = "a1"

RUN_NAME = "May23_16-27-22_"

CHECKPOINT = 1050

NUM_STEPS = 2000

FAULT_MODES = [
    "no_fault",
    "mild_fault",
    "severe_fault"
]


# ==========================================================
# FAULT INJECTION
# ==========================================================

def apply_fault(actions, fault_mode):

    actions_faulted = actions.clone()

    # Example:
    # First leg joints = indices 0:3

    if fault_mode == "mild_fault":

        # 25% torque degradation
        actions_faulted[:, 0:3] *= 0.75

    elif fault_mode == "severe_fault":

        # complete actuator failure
        actions_faulted[:, 0:3] = 0.0

    return actions_faulted


# ==========================================================
# EVALUATION FUNCTION
# ==========================================================

def evaluate_fault(env,
                   policy,
                   fault_mode="no_fault",
                   num_steps=2000):

    obs = env.get_observations()

    total_reward = 0.0

    fall_count = 0

    survived_steps = 0

    initial_x = env.root_states[0, 0].item()

    for step in range(num_steps):

        with torch.no_grad():

            actions = policy(obs.detach())

        # -----------------------------------
        # Apply Faults
        # -----------------------------------

        actions = apply_fault(actions, fault_mode)

        # -----------------------------------
        # Step Environment
        # -----------------------------------

        obs, _, rews, dones, infos = env.step(actions)

        total_reward += rews.mean().item()

        survived_steps += 1

        if dones[0]:

            fall_count += 1

            break

    final_x = env.root_states[0, 0].item()

    distance = final_x - initial_x

    survival_rate = survived_steps / num_steps

    mean_reward = total_reward / survived_steps

    # -----------------------------------
    # Print Results
    # -----------------------------------

    print("\n")
    print("=" * 50)
    print(f"Fault Mode       : {fault_mode}")
    print(f"Mean Reward      : {mean_reward:.3f}")
    print(f"Distance Travelled : {distance:.3f} m")
    print(f"Survival Rate    : {survival_rate*100:.2f}%")
    print(f"Fall Count       : {fall_count}")
    print("=" * 50)
    print("\n")

    return {
        "fault_mode": fault_mode,
        "mean_reward": mean_reward,
        "distance": distance,
        "survival_rate": survival_rate,
        "fall_count": fall_count
    }


# ==========================================================
# MAIN
# ==========================================================

def main():

    # -----------------------------------
    # Arguments
    # -----------------------------------

    args = get_args()

    args.task = TASK_NAME

    args.headless = True

    # -----------------------------------
    # Environment Config
    # -----------------------------------

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # -----------------------------------
    # IMPORTANT:
    # Stable evaluation settings
    # -----------------------------------

    env_cfg.env.num_envs = 1

    env_cfg.terrain.mesh_type = "plane"

    env_cfg.commands.ranges.lin_vel_x = [0.5, 0.5]

    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]

    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]

    # -----------------------------------
    # Create Environment
    # -----------------------------------

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg
    )

    obs = env.get_observations()

    # -----------------------------------
    # Load PPO Policy
    # -----------------------------------

    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg
    )

    model_path = os.path.join(
        "/home/kranthi/legged_gym/logs/rough_a1",
        RUN_NAME,
        f"model_{CHECKPOINT}.pt"
    )

    print(f"Loading model: {model_path}")

    ppo_runner.load(model_path)

    policy = ppo_runner.get_inference_policy(
        device=env.device
    )

    # -----------------------------------
    # Run Evaluations
    # -----------------------------------

    results = []

    for fault_mode in FAULT_MODES:

        result = evaluate_fault(
            env=env,
            policy=policy,
            fault_mode=fault_mode,
            num_steps=NUM_STEPS
        )

        results.append(result)

    # -----------------------------------
    # Final Summary
    # -----------------------------------

    print("\n")
    print("#" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("#" * 60)

    for r in results:

        print(
            f"{r['fault_mode']:15s} | "
            f"Reward: {r['mean_reward']:.3f} | "
            f"Distance: {r['distance']:.3f} m | "
            f"Survival: {r['survival_rate']*100:.2f}%"
        )

    print("#" * 60)
    print("\n")


# ==========================================================
# ENTRY
# ==========================================================

if __name__ == "__main__":

    main()
