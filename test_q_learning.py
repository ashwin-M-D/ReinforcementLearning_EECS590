import numpy as np
from collections import defaultdict
from Environment.gridworld_v2 import GridWorldEnv

def test_q_learning(model_path, num_episodes=5, max_steps=100):
    env = GridWorldEnv() 
    
    try:
        saved_q = np.load(model_path, allow_pickle=True).item()
        q_table = defaultdict(lambda: np.zeros(env.action_space.n), saved_q)
        print(f"Successfully loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Could not find model at {model_path}. Did you train it first?")
        return

    action_names = {0: "Up", 1: "Right", 2: "Down", 3: "Left"}

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\n--- Episode {episode + 1} ---")
        
        while not done and steps < max_steps:
            state_key = tuple(state.flatten()) if isinstance(state, np.ndarray) else state
            
            # Pure exploitation (epsilon = 0)
            q_values = q_table[state_key]
            max_val = np.max(q_values)
            best_actions = np.where(q_values == max_val)[0]
            action = np.random.choice(best_actions)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            env.render()
            
            print(f"Step {steps+1:2d} | State: {str(state_key):10s} | Action: {action_names[action]:5s} | Next: {next_state.tolist()}")
            
            state = next_state
            total_reward += reward
            steps += 1
            
        if done:
            print(f"> Goal reached in {steps} steps! Total Reward: {total_reward:.2f}")
        else:
            print(f"> Failed to reach the goal within {max_steps} steps. Total Reward: {total_reward:.2f}")

if __name__ == "__main__":
    model_file = "TrainedModels/q_learning.npy"
    test_q_learning(model_file, num_episodes=3)