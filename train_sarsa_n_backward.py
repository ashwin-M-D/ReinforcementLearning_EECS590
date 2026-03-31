from Environment.gridworld_v2 import GridWorldEnv
from Agent.sarsa_n_backward_agent import SarsaNAgent

def train(env, agent, num_episodes, max_steps=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        action = agent.choose_action(state)
        agent.reset_traces() 
        
        done = False
        total_reward = 0
        steps = 0
        
        while not done and steps < max_steps: # Added step limit to prevent infinite loops
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            next_action = agent.choose_action(next_state)
            agent.update(state, action, reward, next_state, next_action, done)
            
            state = next_state
            action = next_action
            total_reward += reward
            steps += 1
            
        if (episode + 1) % 50 == 0:
            print(f"SARSA(n) Backward Episode {episode + 1} | Reward: {total_reward:.2f}")

    agent.save_model("TrainedModels/sarsa_n_backward.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    agent = SarsaNAgent(env.action_space, n_steps=3)
    train(env, agent, num_episodes=3000)