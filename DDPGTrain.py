import numpy as np
from tqdm import tqdm
import pickle

from Environment.ShipNavEnv_v1 import ShipNavEnv
from Agent.DDPGAgent import DDPGAgent

from utils.logger import log_hyperparameters

obstacles = []

FileLoc = "./TrainedModels/ddpg"
env = ShipNavEnv()

agent = DDPGAgent(
    alpha=0.0002,
    beta=0.002,
    input_dims=[env.observation_space.shape[0]],
    tau=0.005,
    env=env,
    max_mem=100000,
    batch_size=128,
    layer1_size=512,
    layer2_size=512,
    NoiseType="OU",
    n_actions=env.action_space.shape[0],
    FileLoc=FileLoc,
)

log_hyperparameters(FileLoc, agent.agent_params, env.env_params)

numEpisodes = 20000
verbose_interval = 25
score_smoothening = 100
Pretrained = False

startTrainEpisode = 0

score_history = []
infoHistory = []
AvgScore_history = []

act_loss = []
critic_loss = []


if Pretrained:
    agent.load_models()

    agent.memory.load_buffer(FileLoc + "/replay_buffer.npz")

    with open(FileLoc + "/LossHistory.pkl", "rb") as handle:
        loss_data = pickle.load(handle)
    act_loss = loss_data["ActorLoss"]
    critic_loss = loss_data["CriticLoss"]

    with open(FileLoc + "/ScoreHistory.pkl", "rb") as handle:
        score_history = pickle.load(handle)
    startTrainEpisode = len(score_history)

    with open(FileLoc + "/infoHistory.pkl", "rb") as handle:
        infoHistory = pickle.load(handle)


pbar = tqdm(range(startTrainEpisode, numEpisodes))
for i in pbar:
    obs = env.reset(
        obstacles=obstacles, startpoint=env.DefaultStartPoint, target=env.DefaultTarget
    )
    obs = obs[0]
    done = False
    score = 0
    tempinfoHist = []
    while not done:
        action = agent.choose_action(obs)
        new_state, reward, done1, done2, info = env.step(action)
        done = done1 #or done2
        agent.remember(obs, action, reward, new_state, int(done1 or done2))
        act_loss_t, critic_loss_t = agent.learn()
        act_loss.append(act_loss_t)
        critic_loss.append(critic_loss_t)
        score += reward
        obs = new_state
        tempinfoHist.append(info)


    score_history.append(score)

    infoHistory.append(tempinfoHist)

    if (i + 1) % verbose_interval == 0:
        pbar.set_description("Saving Checkpoint")
        agent.save_models()
        agent.memory.save_buffer(FileLoc + "/replay_buffer.npz")
        with open(FileLoc + "/ScoreHistory.pkl", "wb") as f:
            pickle.dump(score_history, f)
        with open(FileLoc + "/LossHistory.pkl", "wb") as f:
            pickle.dump({"ActorLoss": act_loss, "CriticLoss": critic_loss}, f)
        with open(FileLoc + "/infoHistory.pkl", "wb") as f:
            pickle.dump(infoHistory, f)

    discription = (
        "episode "
        + str(i + 1)
        + "/"
        + str(numEpisodes)
        + " score "
        + str(np.round(score, 2))
        + " trailing "
        + str(score_smoothening)
        + " games avg "
        + str(np.round(np.mean(score_history[-score_smoothening:]), 2))
    )
    pbar.set_description(discription)
