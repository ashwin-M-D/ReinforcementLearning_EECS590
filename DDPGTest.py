from Agent.DDPGAgent import DDPGAgent
from Environment.ShipNavEnv_v1 import ShipNavEnv

obstacles = []
# with open('obstacles_demo1.pkl', 'rb') as handle:
#     obstacles = pickle.load(handle)

FileLoc = "./TrainedModels/ddpg"
SaveAnim=False
env = ShipNavEnv()

agent = DDPGAgent(
    alpha=0.001,
    beta=0.001,
    input_dims=[env.observation_space.shape[0]],
    tau=0.005,
    env=env,
    batch_size=256,
    layer1_size=512,
    layer2_size=512,
    n_actions=env.action_space.shape[0],
    FileLoc=FileLoc,
)

print("... loading checkpoint ...")
agent.load_models()
print("... loaded checkpoint Successfully ...")

numEpisodes = 1

for i in range(numEpisodes):
    obs = env.reset(obstacles=obstacles,startpoint=env.DefaultStartPoint,target=env.DefaultTarget)
    env.render(saveAnim=SaveAnim, logDir=FileLoc, modelName="DDPG")
    obs = obs[0]
    done = False
    score = 0
    while not done:
        action = agent.choose_action(obs)
        new_state, reward, done1, done2, info = env.step(action)
        done = done1 or done2
        score += reward
        obs = new_state
        env.render(saveAnim=SaveAnim, logDir=FileLoc, modelName="DDPG")
    print("episode ", (i + 1), "/", numEpisodes, " score %.2f" % score)
