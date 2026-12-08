#!/usr/bin/env python3
"""Matched PPO ablation with three independently sampled failed actuators.

This script deliberately keeps the existing A1 task, PPO configuration,
fault-type/severity sampler, episode-level assignment, and training duration.
Only the topology of the three affected actuators differs from the original
leg-grouped fault-tolerant experiment.
"""

import os
import json
from collections import Counter

# Isaac Gym must be imported before PyTorch and legged_gym.
from isaacgym import gymapi, gymutil

from legged_gym.envs import *
from legged_gym.utils import task_registry, get_args
from legged_gym.utils.helpers import set_seed
from revision_metadata import build_experiment_metadata


NUM_ITERATIONS = 5000
EXPERIMENT_NAME = "a1_independent_joint_ppo_ablation"


def main():
    args = get_args()
    args.task = "a1"
    args.headless = True

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)

    seed = int(args.seed if args.seed is not None else train_cfg.seed)
    if seed < 0:
        raise ValueError("Use an explicit non-negative seed, e.g. --seed 3")

    args.seed = seed
    env_cfg.seed = seed
    train_cfg.seed = seed
    train_cfg.runner.experiment_name = EXPERIMENT_NAME

    set_seed(seed)

    print("\n========== INDEPENDENT-JOINT PPO ABLATION ==========")
    print("Robot:                 Unitree A1")
    print("Algorithm:             PPO")
    print("Experiment:            ", EXPERIMENT_NAME)
    print("Seed:                  ", seed)
    print("Parallel environments: ", env_cfg.env.num_envs)
    print("Learning iterations:   ", NUM_ITERATIONS)
    print("Fault injection:        Enabled")
    print("Fault topology:         3 distinct joints sampled from 12")
    print("===================================================\n")

    env, env_cfg = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    if getattr(env, "fault_injector", None) is None:
        raise RuntimeError(
            "Fault injector is not initialized. Check LeggedRobot.__init__."
        )

    # IMPORTANT: set this before constructing the PPO runner. Runner
    # initialization resets the environment and assigns initial faults.
    env.fault_sampling_mode = "independent_joint"

    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )

    # Validate all non-healthy assignments after the runner's initial reset.
    leg_sets = {frozenset(v) for v in (
        [0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]
    )}
    nonhealthy_count = 0
    same_leg_count = 0

    for env_id, fault_name in enumerate(env.fault_type):
        if fault_name == "healthy":
            continue
        nonhealthy_count += 1
        joints = [int(j) for j in env.fault_joints[env_id].tolist() if int(j) >= 0]
        if len(joints) != 3 or len(set(joints)) != 3:
            raise RuntimeError(
                f"Invalid independent-joint assignment in env {env_id}: {joints}"
            )
        if any(j < 0 or j >= 12 for j in joints):
            raise RuntimeError(
                f"Out-of-range joint assignment in env {env_id}: {joints}"
            )
        if frozenset(joints) in leg_sets:
            same_leg_count += 1

    initial_fault_counts = dict(Counter(env.fault_type))
    print("\nInitial fault distribution:")
    for fault_name, count in sorted(initial_fault_counts.items()):
        print(f"  {fault_name}: {count}")
    print(
        "Initial non-healthy assignments that happen to form one complete leg:",
        f"{same_leg_count}/{nonhealthy_count}",
    )
    print("PASS: every initial non-healthy assignment contains 3 distinct joints.")

    log_dir = getattr(runner, "log_dir", None)
    if log_dir is None:
        raise RuntimeError("PPO runner did not provide a log directory.")
    os.makedirs(log_dir, exist_ok=True)

    fault_metadata = {
        "enabled": True,
        "fault_sampling_mode": "independent_joint",
        "fault_scope": (
            "Exactly three distinct actuators sampled uniformly without "
            "replacement from all 12 A1 actuators; no leg-membership "
            "constraint is imposed."
        ),
        "affected_actuators_per_fault": 3,
        "joint_count": 12,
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
            "weak_0.6": "Affected actuator torque multiplied by 0.6.",
            "weak_0.3": "Affected actuator torque multiplied by 0.3.",
            "dead": "Affected actuator torque set to zero.",
            "stuck": (
                "Affected desired-action commands fixed at zero; "
                "the PD controller remains active."
            ),
            "noisy_0.05": (
                "Zero-mean Gaussian torque disturbance with standard "
                "deviation equal to 0.05 times the affected actuator "
                "torque limit, applied at each physics substep."
            ),
        },
        "fault_assignment_timing": (
            "Fault condition and affected actuator indices are assigned "
            "when an environment resets and remain fixed for that episode."
        ),
        "sampling_comparison": {
            "reference_method": (
                "One uniformly selected complete leg; its three actuators "
                "are affected."
            ),
            "ablation_method": (
                "One uniformly selected 3-actuator subset from the 12 "
                "actuators, sampled without replacement."
            ),
            "changed_factor": "Affected-actuator topology only.",
        },
    }

    metadata = build_experiment_metadata(
        env_cfg=env_cfg,
        train_cfg=train_cfg,
        experiment_name=EXPERIMENT_NAME,
        seed=seed,
        num_iterations=NUM_ITERATIONS,
        fault_injection=fault_metadata,
        initial_fault_counts=initial_fault_counts,
    )

    metadata["fault_sampling_mode"] = "independent_joint"
    metadata["initial_same_leg_triplet_count"] = same_leg_count
    metadata["initial_nonhealthy_assignment_count"] = nonhealthy_count

    metadata_path = os.path.join(
        log_dir, "independent_joint_ablation_metadata.json"
    )
    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nMetadata saved:", metadata_path)
    print("Starting independent-joint PPO ablation training...")

    runner.learn(
        num_learning_iterations=NUM_ITERATIONS,
        init_at_random_ep_len=True,
    )

    print("\nIndependent-joint PPO ablation completed.")
    print("Seed:", seed)
    print("Log directory:", log_dir)


if __name__ == "__main__":
    main()
