from Environment.gridworld import GridWorldEnv
from Agent.MonteCarlo import MonteCarloAgent # Import the new agent

def train():
    env = GridWorldEnv(size=5)
    # We pass the env so the agent can interact with it
    agent = MonteCarloAgent(env, gamma=0.99, epsilon=0.1)
    
    # Train for 5000 episodes
    agent.solve(num_episodes=10000)
    
    print("\nOptimal Policy Map (0:Up, 1:Right, 2:Down, 3:Left):")
    print(agent.policy)
    
    agent.save_policy("./TrainedModels/policy_mc.npy")

if __name__ == "__main__":
    train()