import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt

class GridWorldEnv(gym.Env):
    """
    A 15x15 Gridworld Environment with Static Obstacles
    Actions: 0: Up, 1: Right, 2: Down, 3: Left
    """
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, obstacles=None):
        super().__init__()
        self.size = 15
        
        # Action space: 4 discrete actions
        self.action_space = spaces.Discrete(4)
        
        # Observation space: The (x, y) coordinates of the agent
        self.observation_space = spaces.Box(
            low=0, high=self.size - 1, shape=(2,), dtype=np.int32
        )

        self.goal_pos = np.array([self.size - 1, self.size - 1], dtype=np.int32)
        self.agent_pos = None
        
        # Define obstacles (walls). If none provided, create a default maze-like structure.
        if obstacles is None:
            self.obstacles = []
            # Wall 1: Top down (Blocks the middle-left)
            for i in range(0, 11):
                self.obstacles.append([i, 4])
            # Wall 2: Bottom up (Blocks the middle-right)
            for i in range(4, 15):
                self.obstacles.append([i, 10])
            self.obstacles = np.array(self.obstacles, dtype=np.int32)
        else:
            self.obstacles = np.array(obstacles, dtype=np.int32)
            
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
        new_pos = np.clip(new_pos, 0, self.size - 1)
        
        # Collision detection: only update position if not hitting an obstacle
        hit_obstacle = False
        if len(self.obstacles) > 0:
            # Check if new_pos matches any row in the obstacles array
            hit_obstacle = np.any(np.all(self.obstacles == new_pos, axis=1))
            
        if not hit_obstacle:
            self.agent_pos = new_pos
        
        # Check if the goal is reached
        terminated = np.array_equal(self.agent_pos, self.goal_pos)
        truncated = False 
        
        # Reward structure (-0.1 step penalty encourages the shortest path)
        reward = 1.0 if terminated else -0.1
        
        info = {}
        return self.agent_pos.copy(), reward, terminated, truncated, info

    def render(self):
        # Initialize the plot on the first render call
        if self.fig is None:
            plt.ion() 
            self.fig, self.ax = plt.subplots(figsize=(6, 6))
            self.ax.set_title(f"{self.size}x{self.size} GridWorld Maze")

        self.ax.clear()
        
        # Create a grid of zeros
        grid = np.zeros((self.size, self.size))
        
        # Color the obstacles (value 0.25)
        for obs in self.obstacles:
            grid[obs[0], obs[1]] = 0.25
            
        # Mark the goal (value 0.5) and the agent (value 1.0)
        grid[self.goal_pos[0], self.goal_pos[1]] = 0.5
        grid[self.agent_pos[0], self.agent_pos[1]] = 1.0

        # Plot the grid
        self.ax.imshow(grid, cmap='viridis', vmin=0, vmax=1)
        
        # Draw gridlines
        self.ax.set_xticks(np.arange(-0.5, self.size, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.size, 1), minor=True)
        self.ax.grid(which="minor", color="black", linestyle='-', linewidth=1)
        self.ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

        plt.pause(0.01) # Faster animation for the larger grid

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig, self.ax = None, None

if __name__ == "__main__":
    # Initialize the environment
    env = GridWorldEnv(size=15)
    
    obs, info = env.reset()
    env.render()
    
    terminated = False
    step_count = 0
    
    # Safeguard: random walks in a 15x15 maze can take forever. 
    # Cut it off at 1000 steps for the test script.
    while not terminated and step_count < 1000:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        step_count += 1
        
    if terminated:
        print(f"Goal reached in {step_count} steps!")
    else:
        print("Max steps reached before finding the goal.")
    env.close()