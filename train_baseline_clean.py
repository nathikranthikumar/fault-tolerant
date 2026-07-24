#!/usr/bin/env python3

"""
Clean PPO Baseline
No actuator fault injection.
"""

from isaacgym import gymapi
from isaacgym import gymutil

from legged_gym.envs import *
from legged_gym.utils import (
    get_args,
    task_registry,
)


def main():

    args = get_args()

    args.task = "a1"

    args.headless = True

    env, env_cfg = task_registry.make_env(
        name=args.task,
        args=args
    )

    # ----------------------------------------------------
    # Disable all fault injection
    # ----------------------------------------------------

    env.force_fault = False

    if hasattr(env, "fault_enabled"):
        env.fault_enabled = False

    if hasattr(env, "fault_injector"):
        env.fault_injector = None

    # ----------------------------------------------------

    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args
    )
    env.fault_enabled = False
    
    print("=" * 60)
    print("PURE PPO BASELINE TRAINING")
    print("=" * 60)

    runner.learn(
        num_learning_iterations=5000,
        init_at_random_ep_len=True
    )

    print("=" * 60)
    print("Training Finished")
    print("=" * 60)


if __name__ == "__main__":
    main()
