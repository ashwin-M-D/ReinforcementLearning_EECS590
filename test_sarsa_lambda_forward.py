import numpy as np
from collections import defaultdict
from Environment.gridworld_v2 import GridWorldEnv

def test_sarsa_lambda_forward(model_path, num_episodes=5, max_steps=1000):
    # Ensure size matches your training environment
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
            # Convert state array to tuple for Q-table lookup
            state_key = tuple(state.flatten()) if isinstance(state, np.ndarray) else state
            
            # Choose the best action (Exploitation)
            action = np.argmax(q_table[state_key])
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            print(f"Step {steps+1:2d} | State: {str(state_key):8s} | Action: {action_names[action]:5s} | Next State: {next_state.tolist()}")
            
            state = next_state
            total_reward += reward
            steps += 1
            
            env.render()  # Optional: visualize the environment at each step
            
        if done:
            print(f"> Goal reached in {steps} steps! Total Reward: {total_reward:.2f}")
        else:
            print(f"> Failed to reach the goal within {max_steps} steps. Total Reward: {total_reward:.2f}")

if __name__ == "__main__":
    model_file = "TrainedModels/sarsa_lambda_forward.npy"
    test_sarsa_lambda_forward(model_file, num_episodes=3)