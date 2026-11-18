#!/usr/bin/env python3

import os
import json
from datetime import datetime
from revision_metadata import build_experiment_metadata

# Isaac Gym must be imported before PyTorch and legged_gym.
from isaacgym import gymapi, gymutil

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import set_seed


NUM_ITERATIONS = 5000
EXPERIMENT_NAME = "a1_clean_ppo_baseline_revision"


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

    # Separate baseline logs from fault-tolerant experiment logs.
    train_cfg.runner.experiment_name = EXPERIMENT_NAME

    # Seed Python, NumPy, PyTorch and CUDA.
    set_seed(seed)

    print("\n========== CLEAN PPO BASELINE ==========")
    print("Robot:                 Unitree A1")
    print("Algorithm:             PPO")
    print("Experiment:            ", EXPERIMENT_NAME)
    print("Seed:                  ", seed)
    print("Environment seed:      ", env_cfg.seed)
    print("PPO seed:              ", train_cfg.seed)
    print("Parallel environments: ", env_cfg.env.num_envs)
    print("Learning iterations:   ", NUM_ITERATIONS)
    print("Fault injection:        Disabled")
    print("========================================\n")

    # Create environment with the synchronized seed.
    env, env_cfg = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    # Disable forced evaluation faults.
    env.force_fault = False

    # Disable the actual environment fault injector BEFORE
    # creating the PPO runner, because runner initialization
    # resets the environment.
    env.fault_injector = None

    # Construct PPO runner.
    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )

    # Verify that the runner's initial reset kept every
    # environment healthy.
    nonhealthy = [
        (index, fault)
        for index, fault in enumerate(env.fault_type)
        if fault != "healthy"
    ]

    if nonhealthy:
        raise RuntimeError(
            "Clean baseline contains non-healthy environments: "
            f"{nonhealthy[:10]}"
        )

    print(
        "\nPASS: All",
        len(env.fault_type),
        "environments are healthy."
    )

    # Save baseline experiment metadata.
    log_dir = getattr(runner, "log_dir", None)

    if log_dir is None:
        raise RuntimeError(
            "PPO runner did not provide a log directory."
        )

    os.makedirs(log_dir, exist_ok=True)

    baseline_fault_metadata = {
        "enabled": False,
        "fault_injector": None,
        "all_environments_healthy": True,
        "description": (
            "PPO baseline without actuator-fault injection. "
            "The same configured domain-randomization settings "
            "are retained as in the fault-tolerant experiment."
        ),
    }

    metadata = build_experiment_metadata(
        env_cfg=env_cfg,
        train_cfg=train_cfg,
        experiment_name=EXPERIMENT_NAME,
        seed=seed,
        num_iterations=NUM_ITERATIONS,
        fault_injection=baseline_fault_metadata,
        initial_fault_counts={"healthy": len(env.fault_type)},
    )

    metadata_path = os.path.join(
        log_dir,
        "baseline_experiment_metadata.json",
    )

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("Metadata saved:", metadata_path)

    print("\nStarting clean PPO baseline training...")

    runner.learn(
        num_learning_iterations=NUM_ITERATIONS,
        init_at_random_ep_len=True,
    )

    print("\nClean PPO baseline training completed.")
    print("Seed:", seed)
    print("Log directory:", log_dir)


if __name__ == "__main__":
    main()
