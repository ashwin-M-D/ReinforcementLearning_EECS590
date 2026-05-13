import matplotlib.pyplot as plt
import os


class RLTracker:
    def __init__(
        self,
        title="Training Progress",
        threshold=None,
        save_path="training_plot.png",
        auto_save_interval=10,
    ):
        self.rewards = []
        self.episodes = []
        self.threshold = threshold
        self.save_path = save_path
        self.auto_save_interval = auto_save_interval
        self.title = title

        # Initialize the plot
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        plt.ion()
        plt.show()

    def update(self, reward):
        """Adds a reward, refreshes the plot, and auto-saves the image."""
        self.rewards.append(reward)
        self.episodes.append(len(self.rewards))
        self._plot()

        # Auto-save every 10 episodes to reduce disk I/O overhead
        if len(self.rewards) % self.auto_save_interval == 0:
            self.save_plot()

    def _plot(self):
        self.ax.clear()

        # 1. Plot raw reward data
        self.ax.plot(
            self.episodes,
            self.rewards,
            label="Reward per Episode",
            alpha=0.3,
            color="blue",
        )

        # 2. Plot moving average (Window of 25 for better smoothing)
        window = 25
        if len(self.rewards) >= window:
            moving_avg = [
                sum(self.rewards[max(0, i - window) : i + 1])
                / len(self.rewards[max(0, i - window) : i + 1])
                for i in range(len(self.rewards))
            ]
            self.ax.plot(
                self.episodes,
                moving_avg,
                label=f"Moving Avg ({window})",
                color="red",
                linewidth=2,
            )

        # 3. Plot Success Threshold (Goal)
        if self.threshold is not None:
            self.ax.axhline(
                y=self.threshold,
                color="green",
                linestyle="--",
                label=f"Goal ({self.threshold})",
            )

        # Formatting
        self.ax.set_title(self.title)
        self.ax.set_xlabel("Episode")
        self.ax.set_ylabel("Total Reward")
        self.ax.legend(loc="upper left")
        self.ax.grid(True, linestyle=":", alpha=0.6)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def save_plot(self):
        """Saves the current state of the plot to a file."""
        self.fig.savefig(self.save_path)

    def finalize(self):
        """Final save and keeps the plot window open."""
        self.save_plot()
        print(f"Final plot saved to {os.path.abspath(self.save_path)}")
        plt.ioff()
        plt.show()
