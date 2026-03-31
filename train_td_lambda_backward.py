from Environment.gridworld_v2 import GridWorldEnv
from Agent.td_lambda_backward_agent import TDLambdaAgent

def train_td_lambda_backward(env, agent, num_episodes, max_steps=1000):
    for episode in range(num_episodes):
        state, _ = env.reset()
        agent.reset_traces()
        
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.update(state, reward, next_state, done)
            
            state = next_state
            steps += 1
            
        if (episode + 1) % 50 == 0:
            status = "Goal" if done else "Timeout"
            print(f"TD(lambda) Backward Episode {episode + 1:4d} | Steps: {steps:4d} | Result: {status}")

    agent.save_model("TrainedModels/td_lambda_backward.npy")

if __name__ == "__main__":
    env = GridWorldEnv()
    agent = TDLambdaAgent(env.action_space)
    train_td_lambda_backward(env, agent, num_episodes=3000)