from Environment.gridworld_v2 import GridWorldEnv
from Agent.q_learning_agent import QLearningAgent

def train_q_learning(env, agent, num_episodes, max_steps=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        
        done = False
        total_reward = 0
        steps = 0
        
        while not done and steps < max_steps:
            # Action is chosen here, but NOT passed to the next step's update
            action = agent.choose_action(state)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # The agent only needs the state, action, reward, and next_state
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
            
        # Decay epsilon at the end of every episode
        agent.decay_epsilon()
            
        if (episode + 1) % 50 == 0:
            status = "Goal" if done else "Timeout"
            print(f"Q-Learning Episode {episode + 1:5d} | Epsilon: {agent.epsilon:.3f} | Reward: {total_reward:.2f} | Result: {status}")

    agent.save_model("TrainedModels/q_learning.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    # Slowed decay rate (0.998) so it explores effectively over 5000 episodes
    agent = QLearningAgent(env.action_space, epsilon_decay=0.998)
    train_q_learning(env, agent, num_episodes=5000)