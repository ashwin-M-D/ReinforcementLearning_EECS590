import matplotlib.pyplot as plt
from Environment.gridworld import GridWorldEnv
from Agent.DynamicProgramming import PolicyIterationAgent

def test():
    # Initialize the environment and agent
    env = GridWorldEnv(size=5)
    agent = PolicyIterationAgent(env)
    
    # Load the pre-trained policy directly into the agent
    try:
        agent.load_policy("./TrainedModels/DP_pi_policy.npy")
    except FileNotFoundError:
        print("Error: './TrainedModels/DP_pi_policy.npy' not found. Please run training first.")
        return
    
    # Reset the environment to get the initial state
    obs, info = env.reset()
    env.render()
    
    terminated = False
    step_count = 0
    
    print("Executing policy...")
    
    # Run the environment loop until the goal is reached
    while not terminated:
        # Get the optimal action from our agent
        action = agent.get_action(obs)
        
        # Take the action in the environment
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        step_count += 1
        
    print(f"Goal optimally reached in {step_count} steps!")
    
    # Keep the final plot open for a moment before closing
    plt.pause(2)
    env.close()

if __name__ == "__main__":
    test()