from Agent.LSTMAgent import LSTM_DDPG_Agent
from Environment.ShipNavEnv_V2 import ShipNavEnv
from tqdm import tqdm

def test_lstm_ddpg():
    FileLoc = "./TrainedModels/lstm_ddpg"
    env = ShipNavEnv()

    # Initialize with same architecture as training
    agent = LSTM_DDPG_Agent(
        alpha=0.0001,
        beta=0.001,
        input_dims=[env.observation_space.shape[0]],
        tau=0.005,
        env=env,
        seq_len=5,
        hidden_size=512,
        batch_size=128,
        n_actions=env.action_space.shape[0],
        chkpt_dir=FileLoc
    )

    print("... Loading LSTM Checkpoint ...")
    try:
        agent.load_models()
        print("... Checkpoint Loaded Successfully ...")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return

    numEpisodes = 1
    count_success = 0
    count_collisions = 0

    prange = tqdm(range(numEpisodes))
    for i in prange:
        obs, _ = env.reset()
        
        agent.reset_history(obs)
        
        done = False
        score = 0
        
        print(f"Starting Episode {i+1}...")
        
        while not done:
            env.render(mode="human")
            
            action = agent.choose_action(obs, evaluate=True)
            
            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            score += reward
            obs = new_state
            
            if done:
                if reward > 950:
                    count_success += 1
                elif reward < -150:
                    count_collisions += 1
            
        print(f"Episode {i + 1}: Score {score:.2f}")

    print("total episodes = ", numEpisodes)
    print("Success count = ",count_success)
    print("Collision count = ",count_collisions)

if __name__ == "__main__":
    test_lstm_ddpg()