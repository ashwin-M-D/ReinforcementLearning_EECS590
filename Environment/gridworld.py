import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt

class GridWorldEnv(gym.Env):
    """
    A simple 5x5 Gridworld Environment
    Actions: 0: Up, 1: Right, 2: Down, 3: Left
    """
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, size=5):
        super().__init__()
        self.size = size
        
        # Action space: 4 discrete actions
        self.action_space = spaces.Discrete(4)
        
        # Observation space: The (x, y) coordinates of the agent
        self.observation_space = spaces.Box(
            low=0, high=self.size - 1, shape=(2,), dtype=np.int32
        )

        self.goal_pos = np.array([self.size - 1, self.size - 1], dtype=np.int32)
        self.agent_pos = None
        
        # Matplotlib variables for rendering
        self.fig = None
        self.ax = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Start the agent at the top-left corner
        self.agent_pos = np.array([0, 0], dtype=np.int32)
        
        info = {}
        return self.agent_pos.copy(), info

    def step(self, action):
        # Define movement: [row_change, col_change]
        directions = {
            0: np.array([-1, 0]),  # Up
            1: np.array([0, 1]),   # Right
            2: np.array([1, 0]),   # Down
            3: np.array([0, -1])   # Left
        }
        
        # Calculate new position and clip it to stay within grid boundaries
        new_pos = self.agent_pos + directions[action]
        self.agent_pos = np.clip(new_pos, 0, self.size - 1)
        
        # Check if the goal is reached
        terminated = np.array_equal(self.agent_pos, self.goal_pos)
        truncated = False # We aren't setting a time limit inside the env itself
        
        # Reward structure
        reward = 1.0 if terminated else -0.1
        
        info = {}
        return self.agent_pos.copy(), reward, terminated, truncated, info

    def render(self):
        # Initialize the plot on the first render call
        if self.fig is None:
            plt.ion() # Turn on interactive mode
            self.fig, self.ax = plt.subplots(figsize=(5, 5))
            self.ax.set_title("Simple GridWorld")

        self.ax.clear()
        
        # Create a grid of zeros
        grid = np.zeros((self.size, self.size))
        
        # Mark the goal (value 0.5) and the agent (value 1.0)
        grid[self.goal_pos[0], self.goal_pos[1]] = 0.5
        grid[self.agent_pos[0], self.agent_pos[1]] = 1.0

        # Plot the grid
        self.ax.imshow(grid, cmap='viridis', vmin=0, vmax=1)
        
        # Draw gridlines
        self.ax.set_xticks(np.arange(-0.5, self.size, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.size, 1), minor=True)
        self.ax.grid(which="minor", color="white", linestyle='-', linewidth=2)
        self.ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

        plt.pause(0.1) # Pause to create an animation effect

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig, self.ax = None, None

if __name__ == "__main__":
    # Initialize the environment
    env = GridWorldEnv(size=5)
    
    # Reset the environment to get the initial state
    obs, info = env.reset()
    env.render()
    
    # Run a random agent until it reaches the goal
    terminated = False
    step_count = 0
    
    while not terminated:
        # Sample a random action from the action space
        action = env.action_space.sample()
        
        # Take the action
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        step_count += 1
        
    print(f"Goal reached in {step_count} steps!")
    env.close()