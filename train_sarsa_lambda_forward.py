from Environment.gridworld_v2 import GridWorldEnv
from Agent.sarsa_lambda_forward_agent import SarsaLambdaAgent

def train(env, agent, num_episodes, max_steps=1000): # Added max_steps
    for episode in range(num_episodes):
        state, _ = env.reset()
        action = agent.choose_action(state)
        
        done = False
        total_reward = 0
        steps = 0 # Track steps
        
        while not done and steps < max_steps: # Added step limit condition
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            next_action = agent.choose_action(next_state)
            
            agent.store_transition(state, action, reward)
            
            state = next_state
            action = next_action
            total_reward += reward
            steps += 1
            
        agent.update_offline()
            
        if (episode + 1) % 50 == 0:
            status = "Goal" if done else "Timeout"
            print(f"SARSA(lambda) Forward Episode {episode + 1} | Reward: {total_reward:.2f} | Result: {status}")

    agent.save_model("TrainedModels/sarsa_lambda_forward.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    agent = SarsaLambdaAgent(env.action_space)
    train(env, agent, num_episodes=1500)