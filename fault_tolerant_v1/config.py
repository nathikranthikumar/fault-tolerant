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

# ============================================================
# Output directory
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
# Fault Scenarios
# ============================================================

FAULT_SCENARIOS = [

    {
        "name": "Healthy",
        "fault_type": "healthy",
        "severity": 1.0
    },

    {
        "name": "Weak_60",
        "fault_type": "weak",
        "severity": 0.60
    },

    {
        "name": "Weak_30",
        "fault_type": "weak",
        "severity": 0.30
    },

    {
        "name": "Dead",
        "fault_type": "dead",
        "severity": 0.0
    },

    {
        "name": "Stuck",
        "fault_type": "stuck",
        "severity": 1.0
    },

    {
        "name": "Noisy",
        "fault_type": "noisy",
        "severity": 0.20
    }

]

# ============================================================
# Robot joints
# ============================================================

FAULT_JOINTS = [0, 1, 2]

# ============================================================
# CSV Files
# ============================================================

RAW_RESULTS_CSV = OUTPUT_DIR / "raw_episode_results.csv"

SUMMARY_CSV = OUTPUT_DIR / "summary_statistics.csv"

PERFORMANCE_CSV = OUTPUT_DIR / "performance_table.csv"

LATEX_TABLE = OUTPUT_DIR / "performance_table.tex"

# ============================================================
# Figures
# ============================================================

REWARD_PLOT = OUTPUT_DIR / "reward_comparison.png"

BOXPLOT = OUTPUT_DIR / "reward_boxplot.png"

FALL_PLOT = OUTPUT_DIR / "fall_rate.png"

SURVIVAL_PLOT = OUTPUT_DIR / "survival_rate.png"

EPISODE_PLOT = OUTPUT_DIR / "episode_length.png"

# ============================================================
# Log file
# ============================================================

LOG_FILE = OUTPUT_DIR / "evaluation.log"
