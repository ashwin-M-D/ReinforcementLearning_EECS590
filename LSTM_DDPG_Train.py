import numpy as np
from tqdm import tqdm
import pickle
import os

from Environment.ShipNavEnv_V2 import ShipNavEnv
from Agent.LSTMAgent import LSTM_DDPG_Agent
from utils.RLTracker import RLTracker


def train_lstm_ddpg():
    FileLoc = "./TrainedModels/lstm_ddpg"
    if not os.path.exists(FileLoc):
        os.makedirs(FileLoc)

    env = ShipNavEnv()
    
    agent = LSTM_DDPG_Agent(
        alpha=0.0001,
        beta=0.001,
        input_dims=[env.observation_space.shape[0]],
        tau=0.005,
        env=env,
        seq_len=5,  # Length of history stack
        hidden_size=512,  # LSTM hidden state size
        max_mem=100000,
        batch_size=128, 
        n_actions=env.action_space.shape[0],
        chkpt_dir=FileLoc,
    )

    numEpisodes = 10000
    score_history = []
    rewards_tracker = RLTracker(
        title="LSTM-DDPG Training Rewards",
        save_path=os.path.join(FileLoc, "LSTM_DDPG_Rewards.png"),
        auto_save_interval=50,
    )

    pbar = tqdm(range(numEpisodes))

    for i in pbar:
        obs, _ = env.reset()

        agent.reset_history(obs)

        done = False
        score = 0

        while not done:
            action = agent.choose_action(obs, evaluate=False)

            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.remember(obs, action, reward, new_state, int(done))

            agent.learn()

            score += reward
            obs = new_state

        score_history.append(score)
        rewards_tracker.update(score)
        avg_score = np.mean(score_history[-100:])

        if (i + 1) % 50 == 0:
            agent.save_models()
            with open(os.path.join(FileLoc, "ScoreHistory.pkl"), "wb") as f:
                pickle.dump(score_history, f)

        pbar.set_description(
            f"LSTM Ep {i+1} | Score {score:.1f} | Avg(100) {avg_score:.1f}"
        )


if __name__ == "__main__":
    train_lstm_ddpg()
