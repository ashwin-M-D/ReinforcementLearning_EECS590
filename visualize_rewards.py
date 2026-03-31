import matplotlib.pyplot as plt
import numpy as np
import pickle

def plot_rewards(score_file_path):
    with open(score_file_path, "rb") as f:
        score_history = pickle.load(f)

    plt.figure(figsize=(10, 6))
    plt.title("Score History")
    plt.xlabel("Episode")
    plt.ylabel("Score")
    plt.grid(True)
    plt.plot(score_history, alpha=0.3, label="Score")
    
    # Calculate and plot moving average
    window = 100
    moving_avg = np.convolve(score_history, np.ones(window)/window, mode='valid')
    plt.plot(range(window-1, len(score_history)), moving_avg, label=f"MA {window}")
    plt.legend()
    
    plt.savefig("./TrainedModels/ddpg/ScoreHistory.png")
    plt.show()


if __name__ == "__main__":
    score_file_path = "./TrainedModels/ddpg/ScoreHistory.pkl"
    plot_rewards(score_file_path)