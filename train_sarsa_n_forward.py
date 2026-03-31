from Environment.gridworld_v2 import GridWorldEnv
from Agent.sarsa_n_forward_agent import SarsaNAgent

def train_sarsa_n(env, agent, num_episodes, max_steps=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        action = agent.choose_action(state)
        agent.clear_buffers()
        agent.store_transition(state, action, 0) # Initial reward is placeholder
        
        done = False
        total_reward = 0
        steps = 0
        
        while not done and steps < max_steps:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated 
            
            next_action = agent.choose_action(next_state)
            
            agent.store_transition(next_state, next_action, reward)
            agent.update(done, next_state, next_action)
            
            state = next_state
            action = next_action
            total_reward += reward
            steps += 1
            
        # Empty the remaining buffer at the end of the episode
        for _ in range(agent.n - 1):
            # Pad all three lists equally (None for state/action, 0 for reward)
            agent.store_transition(None, None, 0) 
            agent.update(done=True)

        if (episode + 1) % 50 == 0:
            print(f"SARSA(n) Episode: {episode + 1} | Total Reward: {total_reward}")

    agent.save_model("TrainedModels/sarsa_n_forward.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    agent = SarsaNAgent(env.action_space, n_steps=3, learning_rate=0.1)
    train_sarsa_n(env, agent, num_episodes=3000)