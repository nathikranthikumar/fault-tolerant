import pandas as pd
import matplotlib.pyplot as plt

plots = [
    ("Train_mean_reward.csv",
     "Training Reward",
     "Mean Reward",
     "reward_curve"),

    ("Train_mean_episode_length.csv",
     "Episode Length",
     "Episode Length",
     "episode_length"),

    ("Episode_rew_tracking_lin_vel.csv",
     "Tracking Linear Velocity Reward",
     "Reward",
     "tracking_lin"),

    ("Episode_rew_tracking_ang_vel.csv",
     "Tracking Angular Velocity Reward",
     "Reward",
     "tracking_ang"),

    ("Loss_value_function.csv",
     "Value Function Loss",
     "Loss",
     "value_loss"),

    ("Loss_surrogate.csv",
     "Surrogate Loss",
     "Loss",
     "surrogate_loss"),

    ("Policy_mean_noise_std.csv",
     "Action Noise Std",
     "Std",
     "noise_std")
]

for file, title, ylabel, outname in plots:

    df = pd.read_csv(file)

    plt.figure(figsize=(6,4))

    plt.plot(
        df["step"],
        df["value"],
        linewidth=2
    )

    plt.xlabel("Training Iteration")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(outname + ".pdf")
    plt.savefig(outname + ".png", dpi=600)

    plt.close()

print("All figures generated.")
