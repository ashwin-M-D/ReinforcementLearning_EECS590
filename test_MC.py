from Environment.gridworld import GridWorldEnv
from Agent.MonteCarlo import MonteCarloAgent # Import the new agent

def test():
    env = GridWorldEnv(size=5)
    # We pass the env so the agent can interact with it
    agent = MonteCarloAgent(env, gamma=0.99, epsilon=0.1)
    
    try:
        agent.load_policy("./TrainedModels/policy_mc.npy")
    except FileNotFoundError:
        print("Error: './TrainedModels/policy_mc.npy' not found. Please run training first.")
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
    
if __name__ == "__main__":
    test()