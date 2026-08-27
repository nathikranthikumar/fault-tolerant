#!/usr/bin/env python3

"""
=============================================================
Reusable Fault-Tolerant Policy Evaluation Engine

Paper:
Learning Fault-Tolerant Quadrupedal Locomotion under
Structured Actuator Failure Injection

Framework:
Isaac Gym
legged_gym
RSL-RL PPO

=============================================================
"""
import argparse

import os

import random
from config import OUTPUT_DIR

from config import RANDOM_SEED

import warnings

warnings.filterwarnings("ignore")

# Isaac Gym must be imported before torch

from isaacgym import gymapi
from isaacgym import gymtorch

import torch 
import numpy as np
import pandas as pd

from pathlib import Path
import imageio

VIDEO_DIR = OUTPUT_DIR / "videos"
IMAGE_DIR = OUTPUT_DIR / "images"
FRAME_DIR = OUTPUT_DIR / "frames"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)

#VIDEO_DIR.mkdir(exist_ok=True)
#IMAGE_DIR.mkdir(exist_ok=True)

# ============================================================
# Reproducibility
# ============================================================
import sys

parser = argparse.ArgumentParser(add_help=False)

parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--fault", type=str, default=None)
parser.add_argument("--record_video", action="store_true",  help="Record evaluation video frames")
parser.add_argument("--output", type=str, default="videos/output.mp4")

args_cmd, remaining = parser.parse_known_args()

# Leave only the arguments that Isaac Gym understands
sys.argv = [sys.argv[0]] + remaining

SEED = args_cmd.seed

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f"\nRunning evaluation with seed {SEED}\n")

#output_file = os.path.join(str
 #   (OUTPUT_DIR),
  #  f"evaluation_seed_{SEED}.csv"
#)

#SEED = 42

#random.seed(RANDOM_SEED)
#np.random.seed(RANDOM_SEED)
#torch.manual_seed(RANDOM_SEED)

#if torch.cuda.is_available():
 #   torch.cuda.manual_seed_all(RANDOM_SEED)

from legged_gym.envs import *
from legged_gym.utils import task_registry
from legged_gym.utils import get_args

torch.set_grad_enabled(False)

# ============================================================
# Configuration
# ============================================================

TASK_NAME = "a1"

RUN_NAME = "Jul16_05-22-47_"

CHECKPOINT = 300

HEADLESS = False

NUM_EPISODES = 100

MAX_STEPS = 1000

MODEL_PATH = os.path.join(

    "/home/kranthi/legged_gym/logs/a1",

    RUN_NAME,

    f"model_{CHECKPOINT}.pt"

)

# ============================================================
# Create Environment
# ============================================================

def create_environment():

    print("\nCreating environment...")

    args = get_args()

    args.task = TASK_NAME

    args.headless = False

    env_cfg, train_cfg = (
        task_registry.get_cfgs(
            name=TASK_NAME
        )
    )

    # deterministic evaluation

    env_cfg.env.num_envs = 1

    env_cfg.noise.add_noise=False

    env_cfg.domain_rand.randomize_friction=False

    env_cfg.domain_rand.push_robots=False

    env_cfg.terrain.curriculum=False

    env_cfg.commands.heading_command=False

    env,_ = task_registry.make_env(

        name=TASK_NAME,

        args=args,

        env_cfg=env_cfg

    )

    print("Environment created.")

    return env,train_cfg

# ============================================================
# Load PPO Policy
# ============================================================

def load_policy(env,train_cfg):

    print("\nLoading PPO policy...")

    args=get_args()

    args.task=TASK_NAME

    runner,_ = task_registry.make_alg_runner(

        env=env,

        name=TASK_NAME,

        args=args,

        train_cfg=train_cfg

    )

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            MODEL_PATH
        )

    runner.load(MODEL_PATH)

    policy = runner.get_inference_policy(

        device=env.device

    )

    print("Policy loaded.")

    return policy

# ============================================================
# Evaluate One Fault Condition
# ============================================================

def evaluate_fault(

        env,

        policy,

        fault_name,

        fault_type,

        severity,

        joints,

        episodes=NUM_EPISODES

):
    # --------------------------------------------------------
    # Configure evaluation fault
    # --------------------------------------------------------

    env.force_fault = True
    env.force_fault_type = fault_type
    env.force_fault_severity = severity
    env.force_fault_joints = joints

    print("\n" + "=" * 60)
    print("Fault :", fault_name)
    print("Type  :", fault_type)
    print("Severity :", severity)
    print("Joints :", joints)
    print("=" * 60)

    rewards=[]

    lengths=[]

    falls=0

    frames = []
    images = []
    frame_folder = FRAME_DIR / fault_name
    frame_folder.mkdir(parents=True, exist_ok=True)

    frame_index = 0

    for ep in range(episodes):

        obs=env.reset()

        if isinstance(obs,tuple):

            obs=obs[0]

        # Apply fault

        #env.fault_type[0]=fault_type

        #env.fault_severity[0]=severity

        #env.fault_joints[0]=torch.tensor(

         #   joints,

          #  dtype=torch.long,

           # device=env.device

        #)

        total_reward=0

        step_count=0

        for step in range(MAX_STEPS):

            #print("Policy inference...")
            with torch.no_grad():

                actions=policy(obs)


            #print("Calling env.step()...")
            obs,_,reward,dones,_=env.step(actions)
           # if args_cmd.record_video:

             #   env.render()

           #     env.gym.step_graphics(env.sim)

            #    env.gym.draw_viewer(
            #        env.viewer,
             #       env.sim,
            #        True
            #    )

           #     env.gym.sync_frame_time(env.sim)
          #  from isaacgym import gymapi

       #     robot_pos = env.root_states[0, :3].cpu().numpy()

         #   cam_pos = gymapi.Vec3(
        #        float(robot_pos[0] + 2.5),
        #        float(robot_pos[1] + 2.5),
       #         1.5
       #     )

            filename = frame_folder / f"{frame_index:06d}.png"

                #env.gym.write_viewer_image_to_file(
                 #   env.viewer,
                 #   str(filename)
                #)

            frame_index += 1
           # if args_cmd.record_video:

               # filename = IMAGE_DIR / f"{fault_name}_{step:05d}.png"

               # env.gym.write_viewer_image_to_file(
                #    env.viewer,
               #     str(filename)
             #   )
            #if args_cmd.record_video and len(images)>0:

           #     png_files = sorted(
            #        IMAGE_DIR.glob(f"{fault_name}_*.png")
              #  )

            #
         #       for file in png_files:

           #         images.append(imageio.imread(file))
#     imageio.mimsave(

         #           VIDEO_DIR / f"{fault_name}.mp4",
         #           images,

          #          fps=30

          #      )

              #  imageio.imwrite(
#
              #      IMAGE_DIR / f"{fault_name}.png",

            #        images[-1]

         #      )

            #else:
               # print("No frames captured. Video not saved.")

            total_reward += reward.item()

            step_count += 1



            if dones.item():

                falls +=1

                break

        rewards.append(total_reward)

        lengths.append(step_count)

        print(

        f"Episode {ep+1}/{episodes} "

        f"Reward={total_reward:.2f} "

        f"Steps={step_count}"

        )

    result={

        "fault":fault_name,

        "reward_mean":

        float(np.mean(rewards)),

        "reward_std":

        float(np.std(rewards)),

        "steps_mean":

        float(np.mean(lengths)),

        "falls":

        int(falls),

        "fall_rate":

        float(falls/episodes)

    }

    print("\nSummary")

    print(result)
    if args_cmd.record_video:

        import subprocess
        import glob

        pngs = sorted(glob.glob(str(frame_folder / "*.png")))

        if len(pngs) > 0:

            video_path = VIDEO_DIR / f"{fault_name}.mp4"

            subprocess.run([
                "ffmpeg",
                "-y",
                "-framerate", "30",
                "-i", str(frame_folder / "%06d.png"),
                "-pix_fmt", "yuv420p",
                str(video_path)
            ])

            middle = pngs[len(pngs)//2]

            import shutil

            shutil.copy(
                middle,
                IMAGE_DIR / f"{fault_name}.png"
            )

            print(f"Saved video : {video_path}")
            print(f"Saved image : {IMAGE_DIR / (fault_name+'.png')}")

        else:

            print("No frames captured.")
    return result

# ============================================================
# Test
# ============================================================
#if __name__=="__main__":

 #   env,train_cfg=create_environment()
  #  policy=load_policy(

   #     env,

    #    train_cfg

    #)

    #result=evaluate_fault(

     #   env,

      #  policy,

       # "Stuck",

        #"stuck",

        #1.0,

       # [0,1,2]

    #)
# ============================================================
# Main
# ============================================================
def main():

    env, train_cfg = create_environment()
    from isaacgym import gymapi

  #  cam_pos = gymapi.Vec3(3.0, -3.0, 1.6)
   #     cam_target
  #  )

    policy = load_policy(env, train_cfg)

    all_faults = {

        "Healthy": ("healthy",1.0,[0,1,2]),

        "Weak60": ("weak",0.6,[0,1,2]),

        "Weak30": ("weak",0.3,[0,1,2]),

        "Dead": ("dead",0.0,[0,1,2]),

        "Stuck": ("stuck",1.0,[0,1,2]),

        "Noisy": ("noisy",1.0,[0,1,2])

    }

    results = []

    if args_cmd.fault is not None:

        #ftype,severity,joints = all_faults[args_cmd.fault]
        fault_name = args_cmd.fault.strip().lower()

        fault_lookup = {
            "healthy": "Healthy",
            "weak60": "Weak60",
            "weak30": "Weak30",
            "stuck": "Stuck",
            "noisy": "Noisy",
            "dead": "Dead",
        }

        if fault_name not in fault_lookup:
            raise ValueError(
                f"Unknown fault '{args_cmd.fault}'. "
                f"Valid faults: {', '.join(fault_lookup.keys())}"
            )

        fault_key = fault_lookup[fault_name]

        ftype, severity, joints = all_faults[fault_key]
        results.append(

            evaluate_fault(

                env,

                policy,

                args_cmd.fault,

                ftype,

                severity,

                joints,

                episodes=NUM_EPISODES

            )

        )

    else:

        for fault_name,(ftype,severity,joints) in all_faults.items():

            results.append(

                evaluate_fault(

                    env,

                    policy,

                    fault_name,

                    ftype,

                    severity,

                    joints

                )

            )
    # ---------------------------------------------------------
    # Save results for this seed
    # ---------------------------------------------------------

    df = pd.DataFrame(results)

    df = df.rename(columns={
        "fault": "Fault",
        "reward_mean": "Mean Reward",
        "reward_std": "Reward Std",
        "steps_mean": "Mean Steps",
        "falls": "Falls",
        "fall_rate": "Fall Rate (%)"
    })

    # Convert fraction to percentage
    df["Fall Rate (%)"] *= 100

    # Add severity column from config
    severity_map = {
        "Healthy": 1.0,
        "Weak60": 0.6,
        "Weak30": 0.3,
        "Dead": 0.0,
        "Stuck": 1.0,
        "Noisy": 1.0
    }

    df["Severity"] = df["Fault"].map(severity_map)

    # Arrange columns
    df = df[
        [
            "Fault",
            "Severity",
            "Mean Reward",
            "Reward Std",
            "Mean Steps",
            "Falls",
            "Fall Rate (%)"
        ]
    ]

    # Save this seed
    seed_file = OUTPUT_DIR / f"evaluation_seed_{SEED}.csv"
    df.to_csv(seed_file, index=False)

    # Also update the latest results file
    latest_file = OUTPUT_DIR / "evaluation_results.csv"
    df.to_csv(latest_file, index=False)

    print(f"\nSaved: {seed_file}")
    print(f"Saved: {latest_file}") 

    return results
if __name__ == "__main__":

    main()
