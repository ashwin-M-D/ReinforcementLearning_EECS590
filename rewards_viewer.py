import pickle
import matplotlib.pyplot as plt
import numpy as np


def plot_rewards(model_name):

    reward_history_path = f"./TrainedModels/{model_name}/ScoreHistory.pkl"  # Path to the saved reward history
    save_path = f"./TrainedModels/{model_name}/{model_name}_Rewards.png"  # Path to save the plot

    with open(reward_history_path, "rb") as f:
        reward_history = pickle.load(f)

    plt.figure(figsize=(12, 6))
    plt.plot(reward_history, alpha=0.3, label="Episode Reward")
    window = 100
    moving_avg_rewards = np.convolve(
        reward_history, np.ones(window) / window, mode="valid"
    )
    plt.plot(
        range(window - 1, len(reward_history)), moving_avg_rewards, label=f"MA {window}"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title(f"{model_name.upper()} Training Rewards")
    plt.legend()
    plt.grid()
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    model_name = "ddpg"  # Name of the model
    plot_rewards(model_name)
