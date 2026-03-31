from Environment.gridworld_v2 import GridWorldEnv
from Agent.td_n_forward_agent import TDNAgent

def train_td_n_forward(env, agent, num_episodes, max_steps=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        agent.clear_buffers()
        agent.store_transition(state, 0)
        
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(next_state, reward)
            agent.update(done, next_state)
            
            state = next_state
            steps += 1
            
        # Flush the n-step buffer at the end of the episode
        for _ in range(agent.n - 1):
            agent.store_transition(None, 0) 
            agent.update(done=True)

        if (episode + 1) % 50 == 0:
            status = "Goal" if done else "Timeout"
            print(f"TD(n) Forward Episode {episode + 1:4d} | Steps: {steps:4d} | Result: {status}")

    agent.save_model("TrainedModels/td_n_forward.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    agent = TDNAgent(env.action_space, n_steps=3)
    train_td_n_forward(env, agent, num_episodes=3000)