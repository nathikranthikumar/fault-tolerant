#!/usr/bin/env python3
"""
=============================================================
Publication-Quality Evaluation for Fault-Aware PPO

Author : Kranthi Kumar
Robot  : Unitree A1
Framework : Isaac Gym + legged_gym
Algorithm : PPO
Purpose : Evaluate trained locomotion policy under
          structured actuator faults and automatically
          generate publication-quality metrics, tables
          and figures.

=============================================================
"""

import os
import sys
import time
import math
import random
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# WSL / GPU SETTINGS
# ------------------------------------------------------------

os.environ["GALLIUM_DRIVER"] = "d3d12"
os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "d3d12"
os.environ["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["MPLBACKEND"] = "Agg"

# ------------------------------------------------------------
# IMPORTANT
# IsaacGym MUST be imported before torch
# ------------------------------------------------------------

from isaacgym import gymapi
from isaacgym import gymtorch

# ------------------------------------------------------------
# Standard Libraries
# ------------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from collections import defaultdict

# ------------------------------------------------------------
# Statistics
# ------------------------------------------------------------
from scipy import stats
from scipy.stats import t

# ------------------------------------------------------------
# Torch
# ------------------------------------------------------------

import torch

torch.set_grad_enabled(False)

# ------------------------------------------------------------
# legged_gym
# ------------------------------------------------------------

from legged_gym.envs import *
from legged_gym.utils import task_registry
from legged_gym.utils import get_args

# ------------------------------------------------------------
# RANDOM SEED
# ------------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------------------------------------
# PROJECT SETTINGS
# ------------------------------------------------------------

TASK_NAME = "a1"

RUN_NAME = "Jun01_04-43-08_"

CHECKPOINT = 1500

NUM_EPISODES = 50

MAX_STEPS = 1000

DEVICE = "cuda"

# ------------------------------------------------------------
# OUTPUT DIRECTORY
# ------------------------------------------------------------

OUTPUT_DIR = Path("paper_results")

OUTPUT_DIR.mkdir(exist_ok=True)

FIGURE_DIR = OUTPUT_DIR / "figures"

FIGURE_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# MODEL PATH
# ------------------------------------------------------------

MODEL_PATH = os.path.join(
    "/home/kranthi/legged_gym/logs/a1",
    RUN_NAME,
    f"model_{CHECKPOINT}.pt"
)

print("=" * 70)
print("Publication Evaluation")
print("=" * 70)
print("Model :", MODEL_PATH)
print("Episodes :", NUM_EPISODES)
print("Steps :", MAX_STEPS)
print("=" * 70)

# ------------------------------------------------------------
# FAULT MODES
# ------------------------------------------------------------

FAULT_MODES = {

    "Healthy":1.00,

    "Mild":0.75,

    "Moderate":0.50,

    "Severe":0.25,

    "Locked":0.00

}

# ------------------------------------------------------------
# LEG INDEX
# ------------------------------------------------------------

# Front Left Leg

FAULT_JOINTS = [0,1,2]

# ------------------------------------------------------------
# DATA STORAGE
# ------------------------------------------------------------

episode_results = []

summary_results = []

all_rewards = defaultdict(list)

all_distances = defaultdict(list)

all_survival = defaultdict(list)

all_energy = defaultdict(list)

all_fall = defaultdict(list)

all_velocity = defaultdict(list)

all_episode_length = defaultdict(list)

print("Initialization completed.")
# ============================================================
# ENVIRONMENT INITIALIZATION
# ============================================================

def create_environment():
    """
    Create evaluation environment.
    """

    args = get_args()

    args.task = TASK_NAME
    args.headless = True

    env_cfg, train_cfg = task_registry.get_cfgs(name=TASK_NAME)

    # -------------------------------
    # Stable evaluation configuration
    # -------------------------------

    env_cfg.env.num_envs = 1

    env_cfg.terrain.mesh_type = "plane"
    env_cfg.commands.heading_command = False
    env_cfg.commands.ranges.lin_vel_x = [0.5, 0.5]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.ranges.heading = [0.0, 0.0]

    env_cfg.noise.add_noise = False

    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False

    env, _ = task_registry.make_env(
        name=TASK_NAME,
        args=args,
        env_cfg=env_cfg
    )
    print("heading_command =", env.cfg.commands.heading_command)
    print("command_ranges =", env.command_ranges)
    print("Command:", env.commands[0].cpu().numpy())
    return env, train_cfg, args


# ============================================================
# LOAD TRAINED PPO MODEL
# ============================================================

def load_policy(env, train_cfg, args):

    print("\nLoading trained PPO model...")

    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=TASK_NAME,
        args=args,
        train_cfg=train_cfg
    )

    print(MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)

    ppo_runner.load(MODEL_PATH)

    policy = ppo_runner.get_inference_policy(
        device=env.device
    )

    print("Model loaded successfully.\n")

    return policy


# ============================================================
# RESET ENVIRONMENT
# ============================================================

def reset_environment(env):

    if hasattr(env, "reset"):
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
    else:

        obs = env.get_observations()

    return obs


# ============================================================
# FAULT INJECTION
# ============================================================

def apply_fault(actions, fault_mode):

    return actions


# ============================================================
# ROBOT STATE ACCESS
# ============================================================

def get_robot_state(env):

    state = {}

    root = env.root_states[0]

    state["x"] = float(root[0])
    state["y"] = float(root[1])
    state["z"] = float(root[2])

    state["qx"] = float(root[3])
    state["qy"] = float(root[4])
    state["qz"] = float(root[5])
    state["qw"] = float(root[6])

    state["vx"] = float(root[7])
    state["vy"] = float(root[8])
    state["vz"] = float(root[9])

    state["wx"] = float(root[10])
    state["wy"] = float(root[11])
    state["wz"] = float(root[12])

    return state


# ============================================================
# ENERGY ESTIMATION
# ============================================================

def estimate_energy(env):

    """
    Mechanical energy approximation.

    Power = torque × joint velocity
    """

    try:

        torque = env.torques[0]

        velocity = env.dof_vel[0]

        power = torch.abs(torque * velocity)

        energy = torch.sum(power).item()

        return energy

    except Exception:

        return 0.0


# ============================================================
# ACTION SMOOTHNESS
# ============================================================

def action_difference(previous_action,
                      current_action):

    if previous_action is None:
        return 0.0

    diff = torch.mean(
        torch.abs(current_action - previous_action)
    )

    return diff.item()
# ============================================================
# FALL DETECTION
# ============================================================

def has_robot_fallen(env):
    """
    Detect whether the robot has fallen.

    Uses base height as the primary criterion.
    """

    try:
        height = env.root_states[0, 2].item()

        # A1 standing height ≈ 0.32–0.35 m
        if height < 0.18:
            return True

        return False

    except Exception:
        return False


# ============================================================
# SINGLE EPISODE EVALUATION
# ============================================================

def evaluate_episode(env,
                     policy,
                     fault_name,
                     episode_id):

    obs = reset_environment(env)

    severity = {
        "Healthy": 1.0,
        "Mild": 0.75,
        "Moderate": 0.50,
        "Severe": 0.25,
        "Locked": 0.0,
    }[fault_name]

    env.fault_severity[:] = severity

    print("Fault severity:", env.fault_severity)
    print("Command:", env.commands[0].cpu().numpy())

    initial_state = get_robot_state(env)

    previous_action = None

    # -----------------------------
    # Episode accumulators
    # -----------------------------

    reward_sum = 0.0
    energy_sum = 0.0
    smoothness_sum = 0.0

    max_velocity = 0.0

    step_counter = 0

    fall = False

    recovery_step = -1

    start_time = time.time()

    # -----------------------------
    # Main evaluation loop
    # -----------------------------

    for step in range(MAX_STEPS):

        with torch.no_grad():
            actions = policy(obs.detach())
            actions = torch.clamp(
                actions,
                -1.0,
                1.0
             )
            if step < 5:
                print("STEP:", step)
                print("OBS shape:", obs.shape)
                print("OBS mean:", obs.mean().item())
                print("OBS std:", obs.std().item())
                print("ACTION mean:", actions.mean().item())
                print("ACTION max:", actions.max().item())
                print("ACTION min:", actions.min().item())

        # -----------------------------
        # Apply actuator fault
        # -----------------------------

        actions = apply_fault(actions, fault_name)

        # -----------------------------
        # Environment step
        # -----------------------------

        obs, _, rewards, dones, infos = env.step(actions)

        reward_sum += rewards.mean().item()

        energy_sum += estimate_energy(env)

        smoothness_sum += action_difference(
            previous_action,
            actions
        )

        previous_action = actions.clone()

        step_counter += 1


        state = get_robot_state(env)

        if step % 100 == 0:

            print("="*60)

            print("root x :", state["x"])
            print("root vx:", state["vx"])

            print("base vel:", env.base_lin_vel[0].cpu().numpy())

            print("commands:", env.commands[0].cpu().numpy())

            print("episode_length:",
                  env.episode_length_buf[0].item())

            print("reset_buf:",
                  env.reset_buf[0].item())

            print("done:",
                  dones[0].item())
            state = get_robot_state(env)
            print(
                f"step={step:4d} "
                f"x={state['x']:.3f} "
                f"root_vx={state['vx']:.3f} "
                f"body_vx={env.base_lin_vel[0,0].item():.3f} "
                f"height={state['z']:.3f} "
                f"cmd={env.commands[0,0].item():.2f}"
            )

        speed = math.sqrt(
            state["vx"] ** 2 +
            state["vy"] ** 2
        )

        if speed > max_velocity:
            max_velocity = speed
        if dones[0]:
            print("DONE")
            print("Reward:", rewards[0].item())
            print("Info:", infos)
            break
        # -----------------------------
        # Fall detection
        # -----------------------------

        if has_robot_fallen(env):

            fall = True

            recovery_step = step

            break

        # -----------------------------
        # Environment termination
        # -----------------------------

        if dones[0]:

            break

    # --------------------------------------------------
    # Final metrics
    # --------------------------------------------------

    final_state = get_robot_state(env)

    elapsed = time.time() - start_time

    distance = final_state["x"] - initial_state["x"]
    print("Initial x :", initial_state["x"])
    print("Final x   :", final_state["x"])
    print("Distance  :", distance)

    avg_velocity = distance / max(step_counter * 0.02, 1e-6)

    survival_rate = step_counter / MAX_STEPS

    episode_reward = reward_sum

    mean_reward = reward_sum / max(step_counter, 1)

    mean_energy = energy_sum / max(step_counter, 1)

    mean_smoothness = smoothness_sum / max(step_counter, 1)

    success = int(not fall)

    # --------------------------------------------------
    # Save episode metrics
    # --------------------------------------------------

    result = {

        "Fault"              : fault_name,

        "Episode"            : episode_id,

        "EpisodeReward"      : episode_reward,

        "MeanReward"         : mean_reward,

        "EpisodeLength"      : step_counter,

        "Distance"           : distance,

        "AverageVelocity"    : avg_velocity,

        "MaximumVelocity"    : max_velocity,

        "SurvivalRate"       : survival_rate,

        "Success"            : success,

        "Fall"               : int(fall),

        "RecoveryStep"       : recovery_step,

        "AverageEnergy"      : mean_energy,

        "ActionSmoothness"   : mean_smoothness,

        "EvaluationTime"     : elapsed

    }

    episode_results.append(result)

    all_rewards[fault_name].append(mean_reward)

    all_distances[fault_name].append(distance)

    all_survival[fault_name].append(survival_rate)

    all_energy[fault_name].append(mean_energy)

    all_fall[fault_name].append(int(fall))

    all_velocity[fault_name].append(avg_velocity)

    all_episode_length[fault_name].append(step_counter)

    return result


# ============================================================
# MULTI-EPISODE EVALUATION
# ============================================================

def evaluate_fault_mode(env,
                        policy,
                        fault_name,
                        num_episodes):

    print("=" * 70)
    print(f"Evaluating {fault_name}")
    print("=" * 70)

    results = []

    for episode in range(NUM_EPISODES):

        print(
            f"Episode {episode+1:02d}/{NUM_EPISODES}",
            end="\r"
        )

        result = evaluate_episode(
            env,
            policy,
            fault_name,
            episode
        )

        results.append(result)

    print()

    return results
# ============================================================
# STATISTICAL FUNCTIONS
# ============================================================

def confidence_interval(data, confidence=0.95):
    """
    Compute 95% confidence interval.
    """
    data = np.asarray(data, dtype=float)

    if len(data) <= 1:
        return 0.0

    sem = np.std(data, ddof=1) / np.sqrt(len(data))
    h = sem * t.ppf((1 + confidence) / 2., len(data) - 1)

    return float(h)


# ============================================================
# BASIC STATISTICS
# ============================================================

def metric_statistics(values):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return {
            "Mean":0,
            "Std":0,
            "Median":0,
            "Min":0,
            "Max":0,
            "CI95":0
        }

    return {

        "Mean":float(np.mean(values)),

        "Std":float(np.std(values, ddof=1))
        if len(values)>1 else 0.0,

        "Median":float(np.median(values)),

        "Min":float(np.min(values)),

        "Max":float(np.max(values)),

        "CI95":confidence_interval(values)

    }


# ============================================================
# PERFORMANCE DEGRADATION
# ============================================================

def performance_degradation(healthy,
                            fault):

    if healthy <= 1e-6:
        return 0.0

    return 100.0 * (healthy - fault) / healthy


# ============================================================
# REWARD RETENTION
# ============================================================

def reward_retention(healthy,
                     fault):

    if healthy <= 1e-6:
        return 0.0

    return 100.0 * fault / healthy


# ============================================================
# ROBUSTNESS INDEX
# ============================================================

def robustness_index(reward_ratio,
                     survival_rate,
                     success_rate):

    """
    Normalized robustness score.

    Output range:
        0.0 ~ 1.0
    """

    return (
        0.4 * reward_ratio +
        0.3 * survival_rate +
        0.3 * success_rate
    )


# ============================================================
# COST OF TRANSPORT
# ============================================================

def cost_of_transport(energy,
                      distance):

    if distance <= 1e-6:
        return 0.0

    return energy / distance


# ============================================================
# AGGREGATE PAPER METRICS
# ============================================================

def compute_summary_statistics():

    print("\n")
    print("="*80)
    print("Computing publication statistics...")
    print("="*80)

    summary_results.clear()

    healthy_reward = np.mean(all_rewards["Healthy"])

    for fault in FAULT_MODES.keys():

        reward_stats = metric_statistics(
            all_rewards[fault]
        )

        distance_stats = metric_statistics(
            all_distances[fault]
        )

        velocity_stats = metric_statistics(
            all_velocity[fault]
        )

        energy_stats = metric_statistics(
            all_energy[fault]
        )

        episode_stats = metric_statistics(
            all_episode_length[fault]
        )

        survival_stats = metric_statistics(
            all_survival[fault]
        )

        # ---------------------------------------
        # Success Rate
        # ---------------------------------------

        success_rate = (
            100.0 *
            np.mean(
                np.array(all_fall[fault]) == 0
            )
        )

        # ---------------------------------------
        # Fall Rate
        # ---------------------------------------

        fall_rate = (
            100.0 *
            np.mean(all_fall[fault])
        )

        # ---------------------------------------
        # Reward retention
        # ---------------------------------------

        retention = reward_retention(
            healthy_reward,
            reward_stats["Mean"]
        )

        # ---------------------------------------
        # Performance degradation
        # ---------------------------------------

        degradation = performance_degradation(
            healthy_reward,
            reward_stats["Mean"]
        )

        # ---------------------------------------
        # Robustness
        # ---------------------------------------

        reward_ratio = reward_stats["Mean"] / max(
            healthy_reward,
            1e-6
        )

        robustness = robustness_index(

            reward_ratio,

            survival_stats["Mean"],

            success_rate / 100.0

        )

        # ---------------------------------------
        # CoT
        # ---------------------------------------

        cot = cost_of_transport(

            energy_stats["Mean"],

            distance_stats["Mean"]

        )

        summary = {

            "Fault" : fault,

            "MeanReward" : reward_stats["Mean"],
            "RewardStd" : reward_stats["Std"],
            "RewardCI95" : reward_stats["CI95"],

            "Distance" : distance_stats["Mean"],
            "DistanceStd" : distance_stats["Std"],

            "Velocity" : velocity_stats["Mean"],

            "EpisodeLength" : episode_stats["Mean"],

            "SurvivalRate" :
                survival_stats["Mean"]*100,

            "SuccessRate" :
                success_rate,

            "FallRate" :
                fall_rate,

            "Energy" :
                energy_stats["Mean"],

            "CostTransport" :
                cot,

            "RewardRetention" :
                retention,

            "PerformanceLoss" :
                degradation,

            "RobustnessIndex" :
                robustness

        }

        summary_results.append(summary)

    print("Statistics completed.\n")


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary_table():

    print("\n")
    print("="*100)
    print("PUBLICATION SUMMARY")
    print("="*100)

    header = (
        "{:<10s}"
        "{:>12s}"
        "{:>12s}"
        "{:>12s}"
        "{:>12s}"
        "{:>12s}"
        "{:>12s}"
    )

    print(header.format(

        "Fault",

        "Reward",

        "Distance",

        "Survival",

        "Fall",

        "Retain",

        "Robust"

    ))

    print("-"*100)

    for r in summary_results:

        print(header.format(

            r["Fault"],

            f"{r['MeanReward']:.2f}",

            f"{r['Distance']:.2f}",

            f"{r['SurvivalRate']:.1f}%",

            f"{r['FallRate']:.1f}%",

            f"{r['RewardRetention']:.1f}%",

            f"{r['RobustnessIndex']:.3f}"

        ))

    print("="*100)
# ============================================================
# CSV EXPORT
# ============================================================

def export_csv_files():

    print("\nSaving CSV files...")

    episode_df = pd.DataFrame(episode_results)
    summary_df = pd.DataFrame(summary_results)

    episode_df.to_csv(
        OUTPUT_DIR / "episode_metrics.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR / "summary_table.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR / "paper_metrics.csv",
        index=False
    )

    print("CSV export completed.")


# ============================================================
# GENERIC BAR PLOT
# ============================================================

def save_bar_plot(values,
                  labels,
                  ylabel,
                  title,
                  filename):

    plt.figure(figsize=(8,5))

    plt.bar(labels, values)

    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{filename}.png",
        dpi=300
    )

    plt.savefig(
        FIGURE_DIR / f"{filename}.pdf"
    )

    plt.close()


# ============================================================
# BOXPLOT
# ============================================================

def save_boxplot(data,
                 labels,
                 ylabel,
                 title,
                 filename):

    plt.figure(figsize=(8,5))

    plt.boxplot(
        data,
        labels=labels,
        showmeans=True
    )

    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{filename}.png",
        dpi=300
    )

    plt.savefig(
        FIGURE_DIR / f"{filename}.pdf"
    )

    plt.close()


# ============================================================
# GENERATE ALL FIGURES
# ============================================================

def generate_figures():

    print("Generating publication figures...")

    labels = [r["Fault"] for r in summary_results]

    reward = [r["MeanReward"] for r in summary_results]

    distance = [r["Distance"] for r in summary_results]

    survival = [r["SurvivalRate"] for r in summary_results]

    fall = [r["FallRate"] for r in summary_results]

    energy = [r["Energy"] for r in summary_results]

    cot = [r["CostTransport"] for r in summary_results]

    robust = [r["RobustnessIndex"] for r in summary_results]

    # Reward

    save_bar_plot(
        reward,
        labels,
        "Mean Reward",
        "Policy Reward",
        "reward_bar"
    )

    # Distance

    save_bar_plot(
        distance,
        labels,
        "Distance (m)",
        "Distance Travelled",
        "distance_bar"
    )

    # Survival

    save_bar_plot(
        survival,
        labels,
        "Survival (%)",
        "Survival Rate",
        "survival_rate"
    )

    # Fall

    save_bar_plot(
        fall,
        labels,
        "Fall Rate (%)",
        "Robot Falls",
        "fall_rate"
    )

    # Energy

    save_bar_plot(
        energy,
        labels,
        "Energy",
        "Estimated Energy Consumption",
        "energy_bar"
    )

    # CoT

    save_bar_plot(
        cot,
        labels,
        "CoT",
        "Cost of Transport",
        "cot_bar"
    )

    # Robustness

    save_bar_plot(
        robust,
        labels,
        "Index",
        "Robustness Index",
        "robustness_index"
    )

    # Reward boxplot

    reward_data = [
        all_rewards[f]
        for f in FAULT_MODES.keys()
    ]

    save_boxplot(
        reward_data,
        list(FAULT_MODES.keys()),
        "Reward",
        "Reward Distribution",
        "reward_boxplot"
    )

    print("Figures completed.")


# ============================================================
# PAPER REPORT
# ============================================================

def generate_statistics_report():

    report = OUTPUT_DIR / "paper_statistics.txt"

    with open(report, "w", encoding="utf-8") as f:

        f.write("="*80 + "\n")
        f.write("PUBLICATION EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")

        for row in summary_results:

            f.write(f"Fault : {row['Fault']}\n")

            f.write(
                f"Reward : "
                f"{row['MeanReward']:.3f} ± "
                f"{row['RewardStd']:.3f}\n"
            )

            f.write(
                f"Distance : "
                f"{row['Distance']:.3f} m\n"
            )

            f.write(
                f"Survival : "
                f"{row['SurvivalRate']:.2f}%\n"
            )

            f.write(
                f"Success : "
                f"{row['SuccessRate']:.2f}%\n"
            )

            f.write(
                f"Fall : "
                f"{row['FallRate']:.2f}%\n"
            )

            f.write(
                f"Energy : "
                f"{row['Energy']:.3f}\n"
            )

            f.write(
                f"CoT : "
                f"{row['CostTransport']:.3f}\n"
            )

            f.write(
                f"Reward Retention : "
                f"{row['RewardRetention']:.2f}%\n"
            )

            f.write(
                f"Performance Loss : "
                f"{row['PerformanceLoss']:.2f}%\n"
            )

            f.write(
                f"Robustness Index : "
                f"{row['RobustnessIndex']:.3f}\n"
            )

            f.write("\n")

    print("Paper report generated.")

# ==========================================================
# PART 6: STATISTICAL ANALYSIS & PUBLICATION METRICS
# ==========================================================



def confidence_interval(data, confidence=0.95):
    """
    Compute confidence interval using Student's t-distribution.
    """
    data = np.asarray(data, dtype=np.float64)

    if len(data) <= 1:
        return 0.0

    sem = stats.sem(data)
    h = sem * stats.t.ppf((1 + confidence) / 2., len(data) - 1)

    return float(h)


def compute_statistics(df):
    """
    Compute publication-quality statistics for each fault mode.
    """

    summary = []

    fault_modes = sorted(df["Fault"].unique())

    for fault in fault_modes:

        temp = df[df["Fault"] == fault]

        rewards = temp["Reward"].values
        distances = temp["Distance"].values
        episode_lengths = temp["EpisodeLength"].values
        survival = temp["SurvivalRate"].values
        velocity = temp["Velocity"].values

        success_rate = 100.0 * np.mean(temp["Success"].values)
        fall_rate = 100.0 * np.mean(temp["Fall"].values)

        row = {

            "Fault": fault,

            # Reward
            "Reward Mean": np.mean(rewards),
            "Reward Std": np.std(rewards),
            "Reward Median": np.median(rewards),
            "Reward Min": np.min(rewards),
            "Reward Max": np.max(rewards),
            "Reward CI95": confidence_interval(rewards),

            # Distance
            "Distance Mean": np.mean(distances),
            "Distance Std": np.std(distances),
            "Distance CI95": confidence_interval(distances),

            # Velocity
            "Velocity Mean": np.mean(velocity),
            "Velocity Std": np.std(velocity),
            "Velocity CI95": confidence_interval(velocity),

            # Episode
            "Episode Length Mean": np.mean(episode_lengths),
            "Episode Length Std": np.std(episode_lengths),

            # Survival
            "Survival Mean": np.mean(survival),
            "Survival Std": np.std(survival),

            # Robustness
            "Success Rate (%)": success_rate,
            "Fall Rate (%)": fall_rate,

            # Number of episodes
            "Episodes": len(temp)

        }

        # Optional metrics if available
        optional_metrics = [

            "TrackingError",
            "RecoveryTime",
            "Energy",
            "TorqueMean",
            "TorqueRMS",
            "CostOfTransport",
            "Roll",
            "Pitch",
            "BaseHeight"

        ]

        for metric in optional_metrics:

            if metric in temp.columns:

                row[f"{metric} Mean"] = temp[metric].mean()
                row[f"{metric} Std"] = temp[metric].std()
                row[f"{metric} CI95"] = confidence_interval(
                    temp[metric].values
                )

        summary.append(row)

    summary_df = pd.DataFrame(summary)

    return summary_df


def print_publication_table(summary_df):
    """
    Print publication-ready summary table.
    """

    print("\n")
    print("=" * 120)
    print("PUBLICATION METRICS")
    print("=" * 120)

    cols = [

        "Fault",
        "Reward Mean",
        "Reward Std",
        "Distance Mean",
        "Success Rate (%)",
        "Fall Rate (%)"

    ]

    print(summary_df[cols].round(3).to_string(index=False))

    print("=" * 120)


def export_statistics(summary_df, output_dir):
    """
    Export statistics tables.
    """

    csv_path = os.path.join(
        output_dir,
        "summary_statistics.csv"
    )

    summary_df.to_csv(csv_path, index=False)

    print(f"Saved: {csv_path}")

    # Publication table
    publication_table = summary_df[[
        "Fault",
        "Reward Mean",
        "Reward Std",
        "Distance Mean",
        "Success Rate (%)",
        "Fall Rate (%)"
    ]]

    publication_csv = os.path.join(
        output_dir,
        "publication_table.csv"
    )

    publication_table.to_csv(
        publication_csv,
        index=False
    )

    print(f"Saved: {publication_csv}")

    # LaTeX table
    latex_path = os.path.join(
        output_dir,
        "publication_table.tex"
    )

    with open(latex_path, "w") as f:

        f.write(
            publication_table.round(3).to_latex(
                index=False,
                float_format="%.3f"
            )
        )

    print(f"Saved: {latex_path}")
# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 80)
    print("FAULT-AWARE PPO : PUBLICATION EVALUATION FRAMEWORK")
    print("=" * 80)

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nResults directory : {OUTPUT_DIR}")
    print(f"Figures directory : {FIGURE_DIR}")

    # --------------------------------------------------------
    # Create Environment
    # --------------------------------------------------------

    print("\nCreating environment...")

    args = get_args()

    args.task = TASK_NAME
    args.headless = True

    env_cfg, train_cfg = task_registry.get_cfgs(
        name=args.task
    )

    env_cfg.env.num_envs = 1
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.commands.heading_command = False

    env_cfg.commands.ranges.lin_vel_x = [0.5, 0.5]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.ranges.heading = [0.0, 0.0]

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg
    )

    # --------------------------------------------------------
    # Load PPO Model
    # --------------------------------------------------------

    print("\nLoading trained policy...")

    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg
    )

    model_path = MODEL_PATH

    print(f"Model : {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found:\n{model_path}"
        )

    ppo_runner.load(model_path)

    policy = ppo_runner.get_inference_policy(
        device=env.device
    )

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Evaluate All Fault Modes
    # --------------------------------------------------------

    print("\nStarting evaluations...\n")

    start_time = time.time()

    for fault_name in FAULT_MODES.keys():

        print("=" * 60)
        print(f"Evaluating : {fault_name}")
        print("=" * 60)

        evaluate_fault_mode(
            env=env,
            policy=policy,
            fault_name=fault_name,
            num_episodes=NUM_EPISODES
        )

    elapsed = time.time() - start_time

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print("\nComputing statistics...")

    compute_summary_statistics()

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    export_csv_files()

    generate_statistics_report()

    generate_figures()

    # --------------------------------------------------------
    # Console Summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 120)
    print("FINAL PUBLICATION SUMMARY")
    print("=" * 120)

    table = pd.DataFrame(summary_results)

    cols = [
        "Fault",
        "MeanReward",
        "RewardStd",
        "Distance",
        "SuccessRate",
        "FallRate",
        "SurvivalRate",
        "RewardRetention",
        "PerformanceLoss",
        "RobustnessIndex"
    ]

    existing_cols = [c for c in cols if c in table.columns]

    print(
        table[existing_cols].round(3).to_string(index=False)
    )

    print("=" * 120)

    print(f"\nTotal evaluation time : {elapsed:.2f} seconds")

    print("\nEvaluation completed successfully.")

    print(f"\nResults saved to : {OUTPUT_DIR}")

    print(f"Figures saved to : {FIGURE_DIR}")

    print("=" * 120)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
