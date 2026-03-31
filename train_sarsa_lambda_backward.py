from Environment.gridworld_v2 import GridWorldEnv
from Agent.sarsa_lambda_backward_agent import SarsaLambdaAgent

def train_sarsa_lambda(env, agent, num_episodes, max_steps=1000):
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
            steps += 1
            
            next_action = agent.choose_action(next_state)
            
            agent.update(state, action, reward, next_state, next_action, done)
            
            state = next_state
            action = next_action
            total_reward += reward
            
        if (episode + 1) % 50 == 0:
            print(f"SARSA(lambda) Episode: {episode + 1} | Total Reward: {total_reward}")

    agent.save_model("TrainedModels/sarsa_lambda_backward.npy")

if __name__ == "__main__":
    env = GridWorldEnv() # Match your new environment
    agent = SarsaLambdaAgent(env.action_space, trace_decay=0.9, learning_rate=0.1)
    train_sarsa_lambda(env, agent, num_episodes=1500)