"""
=============================================================
Configuration File
Fault-Tolerant Quadrupedal Locomotion Evaluation

Paper:
Learning Fault-Tolerant Quadrupedal Locomotion under
Structured Actuator Failure Injection

Author:
Kranthi Kumar
=============================================================
"""

from pathlib import Path
import os

# ============================================================
# Experiment
# ============================================================

TASK_NAME = "a1"

RUN_NAME = "Jul16_05-22-47_"

CHECKPOINT = 300

DEVICE = "cuda"

HEADLESS = True

# ============================================================
# Evaluation
# ============================================================

NUM_EPISODES = 100

MAX_STEPS = 1000

RANDOM_SEED = 42

# Five-fold evaluation seeds
SEEDS = [42, 43, 44, 45, 46]

# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_ROOT / "paper_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Model
# ============================================================

MODEL_PATH = os.path.join(
    "/home/kranthi/legged_gym/logs",
    TASK_NAME,
    RUN_NAME,
    f"model_{CHECKPOINT}.pt"
)

# ============================================================
# Robot joints
# ============================================================

FAULT_JOINTS = [0, 1, 2]

# ============================================================
# Fault scenarios
# ============================================================

FAULT_SCENARIOS = [

    {
        "name": "Healthy",
        "fault_type": "healthy",
        "severity": 1.0,
        "joints": FAULT_JOINTS
    },

    {
        "name": "Weak60",
        "fault_type": "weak",
        "severity": 0.6,
        "joints": FAULT_JOINTS
    },

    {
        "name": "Weak30",
        "fault_type": "weak",
        "severity": 0.3,
        "joints": FAULT_JOINTS
    },

    {
        "name": "Dead",
        "fault_type": "dead",
        "severity": 0.0,
        "joints": FAULT_JOINTS
    },

    {
        "name": "Stuck",
        "fault_type": "stuck",
        "severity": 1.0,
        "joints": FAULT_JOINTS
    },

    {
        "name": "Noisy",
        "fault_type": "noisy",
        "severity": 1.0,
        "joints": FAULT_JOINTS
    }

]

# ============================================================
# CSV Files
# ============================================================

# Single run (one seed)
EVALUATION_CSV = OUTPUT_DIR / "evaluation_results.csv"

# Episode-wise raw data
RAW_RESULTS_CSV = OUTPUT_DIR / "raw_episode_results.csv"

# Summary for one seed
SUMMARY_CSV = OUTPUT_DIR / "summary_statistics.csv"

# Final aggregated statistics (5 seeds)
AGGREGATED_CSV = OUTPUT_DIR / "aggregated_results.csv"

# Paper tables
PERFORMANCE_CSV = OUTPUT_DIR / "performance_table.csv"

LATEX_TABLE = OUTPUT_DIR / "comparison_table.tex"

# ============================================================
# Figures
# ============================================================

REWARD_PLOT = OUTPUT_DIR / "reward_bar.png"

STEP_PLOT = OUTPUT_DIR / "steps_bar.png"

FALL_PLOT = OUTPUT_DIR / "fall_rate_bar.png"

RETENTION_PLOT = OUTPUT_DIR / "reward_retention_bar.png"

ROBUSTNESS_PLOT = OUTPUT_DIR / "robustness_score_bar.png"

# ============================================================
# Logging
# ============================================================

LOG_FILE = OUTPUT_DIR / "evaluation.log"
