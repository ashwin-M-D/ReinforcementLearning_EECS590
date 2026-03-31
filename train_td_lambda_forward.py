from Environment.gridworld_v2 import GridWorldEnv
from Agent.td_lambda_forward_agent import TDLambdaAgent

def train_td_lambda_forward(env, agent, num_episodes, max_steps=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Simply record the trajectory
            agent.store_transition(state, reward)
            
            state = next_state
            steps += 1
            
        # Perform the massive offline update at the end of the episode
        agent.update_offline()
            
        if (episode + 1) % 50 == 0:
            status = "Goal" if done else "Timeout"
            print(f"TD(lambda) Forward Episode {episode + 1:4d} | Steps: {steps:4d} | Result: {status}")

    agent.save_model("TrainedModels/td_lambda_forward.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    agent = TDLambdaAgent(env.action_space)
    train_td_lambda_forward(env, agent, num_episodes=3000)