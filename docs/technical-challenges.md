# Documentation

## Technical Challenges & Bug Log

This file documents the roadblocks, bugs, and surprising conceptual traps encountered while developing the Version 3 of the repository, covering the two different DDPG implementations and the development of the environment.

---

### 1. The environment implementation was more complex than initially expected

To make the environment as realistic as possible, I had to rewrite the entire environment from scratch. It now calculates drag, can handle sway and yaw of the USV as well. The more important implementations were dynamic obstacles and the use of a lidar sensor for the USV to use as input for the controller.

### 2. Slow Training times

**The Problem:** The models took anywhere from 96hrs to 120 hours to complete training over 10,000 episodes.
**The Cause:**  The models were trained on Nvidia GPUs however, the bottleneck was the gymnasium simulation, which runs solely on CPU.
**The Fix:** Make the environment script efficient by parallelizing the code and also utilise GPU compute for vector calculations. This fix, however, has not been implemented in this version.

### 3. The DDPG agent did not perform well

**The Problem:** The DDPG agent was unable to learn an optimal policy.
**The Cause:** The problem is that the dynamic obstacles throw off the agent. It is unable to make decisions that were avoiding these obstacles resulting in too few sucessful episodes. This inturn results in the agent never being able to learn the optimal policy.
**The Fix:** The fix was to implement a modified DDPG agent that has the ability to handle temporal information. This was done by adding LSTM layers to the Actor and Critic networks.

### 4. The LSTM-DDPG agent was unable to learn an optimal policy

**The Problem:** The LSTM-DDPG agent performed much better than DDPG but was still unable to reach the target most of the time. The agent gets close to the target and avoids all obstacles along the way. However, it starts circling near the target instead of reaching the target to end the episode.
**The Cause:** The reward function seems to inadvertantly generate a policy that favours the agent to circle close to the target rather than end the episode.
**The Fix:** The agent implementation is correct and does not need modification. The modification would be to change the reward function to have a higher reward to reach the target. Doing this would incentivise the agent to reach the target instead of circling near it. This fix, however,as not been implemented in this version.

---
