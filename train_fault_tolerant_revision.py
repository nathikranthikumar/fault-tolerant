#!/usr/bin/env python3

import os
import json
from datetime import datetime
from revision_metadata import build_experiment_metadata
from collections import Counter

# Isaac Gym must be imported before PyTorch and legged_gym.
from isaacgym import gymapi, gymutil

from legged_gym.envs import *
from legged_gym.utils import task_registry, get_args
from legged_gym.utils.helpers import set_seed


NUM_ITERATIONS = 5000
EXPERIMENT_NAME = "a1_fault_tolerant_revision"


def main():

    args = get_args()

    args.task = "a1"
    args.headless = True

    # Load environment and PPO configurations.
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    # Use the same positive seed for environment and PPO.
    seed = int(
        args.seed if args.seed is not None else train_cfg.seed
    )

    if seed < 0:
        raise ValueError(
            "Use an explicit non-negative seed, for example --seed 1"
        )

    args.seed = seed
    env_cfg.seed = seed
    train_cfg.seed = seed

    # Separate experiment logs from the clean baseline.
    train_cfg.runner.experiment_name = EXPERIMENT_NAME

    # Seed Python, NumPy, PyTorch and CUDA.
    set_seed(seed)

    print("\n========== FAULT-TOLERANT TRAINING ==========")
    print("Robot:                 Unitree A1")
    print("Algorithm:             PPO")
    print("Experiment:            ", EXPERIMENT_NAME)
    print("Seed:                  ", seed)
    print("Environment seed:      ", env_cfg.seed)
    print("PPO seed:              ", train_cfg.seed)
    print("Parallel environments: ", env_cfg.env.num_envs)
    print("Learning iterations:   ", NUM_ITERATIONS)
    print("Fault injection:        Enabled")
    print("=============================================\n")

    # Create the environment after setting the seed.
    env, env_cfg = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    if getattr(env, "fault_injector", None) is None:
        raise RuntimeError(
            "Fault injector is not initialized. "
            "Check LeggedRobot.__init__."
        )

    # Create PPO runner. Its initialization resets the environment
    # and generates the initial fault assignments.
    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )

    # Count the initially assigned fault conditions.
    fault_counts = dict(Counter(env.fault_type))

    print("\nInitial fault distribution:")
    for fault_name, count in sorted(fault_counts.items()):
        print(f"  {fault_name}: {count}")

    # Record experiment configuration.
    log_dir = getattr(runner, "log_dir", None)

    if log_dir is None:
        raise RuntimeError(
            "PPO runner did not provide a log directory."
        )

    os.makedirs(log_dir, exist_ok=True)

    fault_metadata = {
        "enabled": True,
        "fault_scope": (
            "One randomly selected complete leg per "
            "non-healthy environment episode"
        ),
        "affected_actuators_per_fault": 3,
        "leg_joint_mapping": {
            "FL": [0, 1, 2],
            "FR": [3, 4, 5],
            "RL": [6, 7, 8],
            "RR": [9, 10, 11],
        },
        "sampling_probabilities": {
            "healthy": 1.0 / 6.0,
            "weak_0.6": 1.0 / 6.0,
            "weak_0.3": 1.0 / 6.0,
            "dead": 1.0 / 6.0,
            "stuck": 1.0 / 6.0,
            "noisy_0.05": 1.0 / 6.0,
        },
        "definitions": {
            "healthy": "All actuators operate normally.",
            "weak_0.6": (
                "Affected actuator torque multiplied by 0.6."
            ),
            "weak_0.3": (
                "Affected actuator torque multiplied by 0.3."
            ),
            "dead": (
                "Affected actuator torque set to zero."
            ),
            "stuck": (
                "Affected desired-action commands fixed at zero; "
                "PD controller remains active."
            ),
            "noisy_0.05": (
                "Zero-mean Gaussian torque disturbance with "
                "standard deviation equal to 0.05 times the "
                "affected actuator torque limit, applied at "
                "each physics substep."
            ),
        },
        "fault_assignment_timing": (
            "Fault condition is assigned when an environment resets "
            "and remains fixed for that episode."
        ),
    }

    metadata = build_experiment_metadata(
        env_cfg=env_cfg,
        train_cfg=train_cfg,
        experiment_name=EXPERIMENT_NAME,
        seed=seed,
        num_iterations=NUM_ITERATIONS,
        fault_injection=fault_metadata,
        initial_fault_counts=fault_counts,
    )

    metadata_path = os.path.join(
        log_dir,
        "revision_experiment_metadata.json",
    )

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nMetadata saved:", metadata_path)

    print("\nStarting fault-tolerant PPO training...")

    runner.learn(
        num_learning_iterations=NUM_ITERATIONS,
        init_at_random_ep_len=True,
    )

    print("\nFault-tolerant training completed.")
    print("Seed:", seed)
    print("Log directory:", log_dir)


if __name__ == "__main__":
    main()
