import os
import random


from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry

import torch

def apply_random_faults(actions, iteration):

    # Curriculum fault probability
    fault_prob = min(0.5, iteration / 1000.0)

    # No fault this step
    if random.random() > fault_prob:
        return actions

    # Random joint selection
    fault_joint = random.randint(0, 11)

    # Fault severity
    severity = random.choice([
        0.0,   # locked actuator
        0.2,   # severe fault
        0.5    # mild fault
    ])

    # Apply torque degradation
    actions[:, fault_joint] *= severity

    return actions


def main():

    args = get_args()

    # Create environment
    env, env_cfg = task_registry.make_env(
        name="a1",
        args=args
    )

    # Create PPO runner using ORIGINAL stable implementation
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name="a1",
        args=args
    )

    # Get policy
    policy = ppo_runner.get_inference_policy(
        device=env.device
    )

    # Reset environment
    obs = env.get_observations()
    privileged_obs = obs
    num_iterations = train_cfg.runner.max_iterations

    print("\n================================================")
    print("FAULT-TOLERANT PPO TRAINING STARTED")
    print("================================================\n")

    for it in range(num_iterations):

        # Rollout collection
        for i in range(ppo_runner.num_steps_per_env):

            with torch.no_grad():

                # PPO action generation
                actions = ppo_runner.alg.act(
                    obs,
                    privileged_obs
                )

                # Apply actuator faults
                actions = apply_random_faults(
                    actions,
                    it
                )

            # Step environment
            next_obs, privileged_obs, rewards, dones, infos = env.step(actions)

            if privileged_obs is None:
                privileged_obs = next_obs

            # Process PPO transition
            ppo_runner.alg.process_env_step(
                rewards,
                dones,
                infos
            )

            # Update observations
            obs = next_obs
            ppo_runner.alg.transition.observations = obs
            ppo_runner.alg.transition.critic_observations = privileged_obs
            ppo_runner.alg.transition.actions = actions
            ppo_runner.alg.transition.rewards = rewards
            ppo_runner.alg.transition.dones = dones

        # PPO update
        ppo_runner.alg.compute_returns(privileged_obs)

        mean_value_loss, mean_surrogate_loss = (
            ppo_runner.alg.update()
        )

        # Logging
        if it % 1 == 0:

            print("\n====================================")
            print(f"Iteration {it}")
            print("====================================")

            print(f"Value Loss: {mean_value_loss:.4f}")
            print(f"Surrogate Loss: {mean_surrogate_loss:.4f}")

            # Current curriculum probability
            current_fault_prob = min(
                0.5,
                it / 1000.0
            )

            print(
                f"Fault Probability: "
                f"{current_fault_prob:.3f}"
            )

        # Save model
        if it % 50 == 0:


            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            save_path = os.path.join(
                ppo_runner.log_dir,
                f"model_{it}.pt"
            )

            ppo_runner.save(save_path)

            print(f"\nSaved model: {save_path}")


if __name__ == "__main__":
    main()
