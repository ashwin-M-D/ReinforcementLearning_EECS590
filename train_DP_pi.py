from Environment.gridworld import GridWorldEnv
from Agent.DynamicProgramming import PolicyIterationAgent

def train():
    print("Initializing environment and agent...")
    env = GridWorldEnv(size=5)
    agent = PolicyIterationAgent(env, gamma=0.99)
    
    print("Solving the environment using Policy Iteration...")
    agent.solve()
    
    print("\nOptimal Policy Map (0:Up, 1:Right, 2:Down, 3:Left):")
    print(agent.policy)
    
    # Use the agent's built-in save method
    agent.save_policy("./TrainedModels/DP_pi_policy.npy")

if __name__ == "__main__":
    train()