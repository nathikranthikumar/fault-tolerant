#!/usr/bin/env python3

import math
from datetime import datetime


def build_experiment_metadata(
    env_cfg,
    train_cfg,
    experiment_name,
    seed,
    num_iterations,
    fault_injection,
    initial_fault_counts=None,
):
    """Build reproducibility metadata shared by both A1 experiments."""

    sim_dt = float(env_cfg.sim.dt)
    decimation = int(env_cfg.control.decimation)
    control_dt = sim_dt * decimation

    reward_names = [
        "tracking_lin_vel",
        "tracking_ang_vel",
        "lin_vel_z",
        "ang_vel_xy",
        "torques",
        "dof_acc",
        "feet_air_time",
        "collision",
        "action_rate",
        "termination",
        "orientation",
        "dof_vel",
        "base_height",
        "feet_stumble",
        "stand_still",
    ]

    configured_rewards = {
        name: float(getattr(env_cfg.rewards.scales, name))
        for name in reward_names
    }

    active_rewards = {
        name: coefficient
        for name, coefficient in configured_rewards.items()
        if coefficient != 0.0
    }

    effective_rewards = {
        name: coefficient * control_dt
        for name, coefficient in active_rewards.items()
    }

    max_episode_steps = math.ceil(
        float(env_cfg.env.episode_length_s) / control_dt
    )

    push_interval_steps = math.ceil(
        float(env_cfg.domain_rand.push_interval_s) / control_dt
    )

    return {
        "experiment": experiment_name,
        "robot": "Unitree A1",
        "simulator": "NVIDIA Isaac Gym",
        "physics_engine": "PhysX",
        "algorithm": "PPO",
        "seed": int(seed),
        "num_envs": int(env_cfg.env.num_envs),
        "observation_dimension": int(env_cfg.env.num_observations),
        "action_dimension": int(env_cfg.env.num_actions),
        "num_learning_iterations_requested": int(num_iterations),
        "rollout_steps_per_environment_per_iteration": int(
            train_cfg.runner.num_steps_per_env
        ),
        "total_parallel_environment_transitions": int(
            num_iterations
            * train_cfg.runner.num_steps_per_env
            * env_cfg.env.num_envs
        ),
        "configured_runner_max_iterations": int(
            train_cfg.runner.max_iterations
        ),
        "timestamp": datetime.now().isoformat(),

        "policy": {
            "policy_class": train_cfg.runner.policy_class_name,
            "actor_hidden_dimensions": list(
                train_cfg.policy.actor_hidden_dims
            ),
            "critic_hidden_dimensions": list(
                train_cfg.policy.critic_hidden_dims
            ),
            "activation": train_cfg.policy.activation,
            "initial_action_noise_std": float(
                train_cfg.policy.init_noise_std
            ),
        },

        "ppo": {
            "value_loss_coefficient": float(
                train_cfg.algorithm.value_loss_coef
            ),
            "clipped_value_loss": bool(
                train_cfg.algorithm.use_clipped_value_loss
            ),
            "clip_parameter": float(
                train_cfg.algorithm.clip_param
            ),
            "entropy_coefficient": float(
                train_cfg.algorithm.entropy_coef
            ),
            "learning_epochs": int(
                train_cfg.algorithm.num_learning_epochs
            ),
            "mini_batches": int(
                train_cfg.algorithm.num_mini_batches
            ),
            "learning_rate": float(
                train_cfg.algorithm.learning_rate
            ),
            "learning_rate_schedule": str(
                train_cfg.algorithm.schedule
            ),
            "discount_factor_gamma": float(
                train_cfg.algorithm.gamma
            ),
            "gae_lambda": float(
                train_cfg.algorithm.lam
            ),
            "desired_kl": float(
                train_cfg.algorithm.desired_kl
            ),
            "maximum_gradient_norm": float(
                train_cfg.algorithm.max_grad_norm
            ),
            "rollout_steps_per_environment": int(
                train_cfg.runner.num_steps_per_env
            ),
            "checkpoint_save_interval": int(
                train_cfg.runner.save_interval
            ),
        },

        "simulation": {
            "simulation_dt_seconds": sim_dt,
            "physics_substeps": int(env_cfg.sim.substeps),
            "control_decimation": decimation,
            "control_timestep_seconds": control_dt,
            "control_frequency_hz": 1.0 / control_dt,
            "gravity_m_per_s2": list(env_cfg.sim.gravity),
            "up_axis": int(env_cfg.sim.up_axis),
            "control_type": str(env_cfg.control.control_type),
            "action_scale": float(env_cfg.control.action_scale),
            "stiffness": dict(env_cfg.control.stiffness),
            "damping": dict(env_cfg.control.damping),
            "episode_duration_seconds": float(
                env_cfg.env.episode_length_s
            ),
            "maximum_episode_control_steps": max_episode_steps,
            "terrain_mesh_type": str(env_cfg.terrain.mesh_type),
            "physx": {
                "num_threads": int(env_cfg.sim.physx.num_threads),
                "solver_type": int(env_cfg.sim.physx.solver_type),
                "position_iterations": int(
                    env_cfg.sim.physx.num_position_iterations
                ),
                "velocity_iterations": int(
                    env_cfg.sim.physx.num_velocity_iterations
                ),
                "contact_offset": float(
                    env_cfg.sim.physx.contact_offset
                ),
                "rest_offset": float(
                    env_cfg.sim.physx.rest_offset
                ),
                "bounce_threshold_velocity": float(
                    env_cfg.sim.physx.bounce_threshold_velocity
                ),
                "max_depenetration_velocity": float(
                    env_cfg.sim.physx.max_depenetration_velocity
                ),
                "contact_collection": int(
                    env_cfg.sim.physx.contact_collection
                ),
            },
        },

        "observation": {
            "dimension": int(env_cfg.env.num_observations),
            "components": [
                "base_linear_velocity_xyz: 3",
                "base_angular_velocity_xyz: 3",
                "projected_gravity_xyz: 3",
                "commanded_velocity_and_yaw_rate: 3",
                "joint_position_error: 12",
                "joint_velocity: 12",
                "previous_policy_actions: 12",
            ],
            "noise_enabled": bool(env_cfg.noise.add_noise),
            "observation_clip": float(
                env_cfg.normalization.clip_observations
            ),
            "action_clip": float(
                env_cfg.normalization.clip_actions
            ),
            "observation_scales": {
                "linear_velocity": float(
                    env_cfg.normalization.obs_scales.lin_vel
                ),
                "angular_velocity": float(
                    env_cfg.normalization.obs_scales.ang_vel
                ),
                "joint_position": float(
                    env_cfg.normalization.obs_scales.dof_pos
                ),
                "joint_velocity": float(
                    env_cfg.normalization.obs_scales.dof_vel
                ),
                "height_measurements": float(
                    env_cfg.normalization.obs_scales.height_measurements
                ),
            },
        },

        "commands": {
            "number_of_commands": int(env_cfg.commands.num_commands),
            "resampling_interval_seconds": float(
                env_cfg.commands.resampling_time
            ),
            "heading_command_enabled": bool(
                env_cfg.commands.heading_command
            ),
            "curriculum_enabled": bool(
                env_cfg.commands.curriculum
            ),
            "ranges": {
                "linear_velocity_x_m_per_s": list(
                    env_cfg.commands.ranges.lin_vel_x
                ),
                "linear_velocity_y_m_per_s": list(
                    env_cfg.commands.ranges.lin_vel_y
                ),
                "angular_velocity_yaw_rad_per_s": list(
                    env_cfg.commands.ranges.ang_vel_yaw
                ),
                "heading_rad": list(
                    env_cfg.commands.ranges.heading
                ),
            },
            "heading_mode_note": (
                "When heading_command is enabled, yaw-rate command "
                "is recomputed from heading error."
            ),
        },

        "domain_randomization": {
            "randomize_friction": bool(
                env_cfg.domain_rand.randomize_friction
            ),
            "friction_range": list(
                env_cfg.domain_rand.friction_range
            ),
            "randomize_base_mass": bool(
                env_cfg.domain_rand.randomize_base_mass
            ),
            "added_base_mass_range_kg": list(
                env_cfg.domain_rand.added_mass_range
            ),
            "push_robots": bool(
                env_cfg.domain_rand.push_robots
            ),
            "push_interval_seconds": float(
                env_cfg.domain_rand.push_interval_s
            ),
            "push_interval_control_steps": push_interval_steps,
            "maximum_horizontal_push_velocity_m_per_s": float(
                env_cfg.domain_rand.max_push_vel_xy
            ),
        },

        "asset_and_contact_settings": {
            "robot_asset": str(env_cfg.asset.file),
            "robot_name": str(env_cfg.asset.name),
            "foot_body_name": str(env_cfg.asset.foot_name),
            "penalized_contact_bodies": list(
                env_cfg.asset.penalize_contacts_on
            ),
            "termination_contact_bodies": list(
                env_cfg.asset.terminate_after_contacts_on
            ),
        },

        "reward": {
            "configured_coefficients_before_dt_scaling": (
                configured_rewards
            ),
            "active_nonzero_coefficients": active_rewards,
            "effective_coefficients_after_dt_scaling": (
                effective_rewards
            ),
            "coefficient_scaling_timestep_seconds": control_dt,
            "only_positive_rewards": bool(
                env_cfg.rewards.only_positive_rewards
            ),
            "ordinary_reward_clipping": (
                "The sum of ordinary reward terms is clipped "
                "from below at zero."
            ),
            "termination_reward_coefficient": float(
                configured_rewards["termination"]
            ),
            "termination_reward_active": configured_rewards["termination"] != 0.0,
            "tracking_sigma": float(
                env_cfg.rewards.tracking_sigma
            ),
            "feet_air_time_reference_seconds": 0.5,
            "feet_contact_threshold_newtons": 1.0,
            "collision_contact_threshold_newtons": 0.1,
        },

        "termination": {
            "base_contact_force_threshold_newtons": 1.0,
            "maximum_episode_steps": max_episode_steps,
            "timeout_comparison": "episode_length_buf > max_episode_length",
        },

        "fault_injection": fault_injection,
        "initial_fault_counts": initial_fault_counts,
    }
