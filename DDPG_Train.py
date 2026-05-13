import numpy as np
from tqdm import tqdm
import pickle
import os

# Import the new environment
from Environment.ShipNavEnv_V2 import ShipNavEnv
from Agent.DDPGAgent import DDPGAgent
from utils.RLTracker import RLTracker


def train_ddpg():
    FileLoc = "./TrainedModels/ddpg"
    if not os.path.exists(FileLoc):
        os.makedirs(FileLoc)

    # Initialize New Environment
    env = ShipNavEnv()

    agent = DDPGAgent(
        alpha=0.0001,
        beta=0.001,
        input_dims=[env.observation_space.shape[0]],
        tau=0.005,
        env=env,
        max_mem=100000,
        batch_size=512,
        layer1_size=512,
        layer2_size=512,
        n_actions=env.action_space.shape[0],
        NoiseType="OU",
        FileLoc=FileLoc,
    )

    numEpisodes = 10000

    score_history = []

    rewards_tracker = RLTracker(
        title="DDPG Training Rewards",
        save_path=os.path.join(FileLoc, "DDPG_Rewards.png"),
        auto_save_interval=50,
    )

    pbar = tqdm(range(numEpisodes))

    for i in pbar:
        obs, _ = env.reset()
        done = False
        score = 0

        while not done:
            action = agent.choose_action(obs)
            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.remember(obs, action, reward, new_state, int(done))

            # DDPG Agent returns losses
            act_loss, critic_loss = agent.learn()

            score += reward
            obs = new_state

        score_history.append(score)
        rewards_tracker.update(score)
        avg_score = np.mean(score_history[-100:])

        if (i + 1) % 50 == 0:
            agent.save_models()
            with open(os.path.join(FileLoc, "ScoreHistory.pkl"), "wb") as f:
                pickle.dump(score_history, f)

        pbar.set_description(f"Ep {i+1} | Score {score:.1f} | Avg {avg_score:.1f}")


if __name__ == "__main__":
    train_ddpg()
