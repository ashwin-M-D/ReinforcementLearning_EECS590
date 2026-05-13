from Agent.DDPGAgent import DDPGAgent
from Environment.ShipNavEnv_V2 import ShipNavEnv
from tqdm import tqdm
import os

def test_ddpg():
    FileLoc = "./TrainedModels/ddpg"
    env = ShipNavEnv()

    agent = DDPGAgent(
        alpha=0.0001,
        beta=0.001,
        input_dims=[env.observation_space.shape[0]],
        tau=0.005,
        env=env,
        batch_size=256,
        layer1_size=512,
        layer2_size=512,
        n_actions=env.action_space.shape[0],
        NoiseType=None, # No noise for testing
        FileLoc=FileLoc,
    )

    print("... loading checkpoint ...")
    agent.load_models()
    print("... loaded checkpoint Successfully ...")

    numEpisodes = 1
    count_success = 0
    count_collisions = 0

    prange = tqdm(range(numEpisodes))
    for i in prange:
        obs, _ = env.reset()
        done = False
        score = 0
        
        while not done:
            env.render(mode="human")
            
            action = agent.choose_action(obs)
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
    test_ddpg()