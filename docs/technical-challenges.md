# Documentation

## Technical Challenges & Bug Log

This file documents the roadblocks, bugs, and surprising conceptual traps encountered while developing the Version 2 repository, covering both classical tabular methods and modern Deep Reinforcement Learning (DDPG).

### 1. The Modern Gymnasium API Tuple-Unpacking Error (Classical RL)

**The Problem:** When implementing the Q-tables using Python's `defaultdict`, the scripts continually crashed with `TypeError: unhashable type: 'numpy.ndarray'`.
**The Cause:** While I wrote a helper method `_to_key()` to convert NumPy coordinate arrays into hashable tuples, the `env.reset()` function from the modern `gymnasium` API actually returns a tuple of `(observation, info)`. The agent was trying to hash a tuple containing a dictionary, which is impossible.
**The Fix:** Updated the training loops to strictly unpack the new API returns: `state, _ = env.reset()` and `next_state, reward, terminated, truncated, _ = env.step(action)`.

### 2. The Forward-View Buffer Index Trap (Classical RL)

**The Problem:** The SARSA(n) Forward-View agent crashed with an `IndexError` at the very end of the episode.
**The Cause:** Forward-view algorithms require a rolling buffer of n steps. At the end of an episode, there are trailing states in the buffer that haven't been updated yet because the future states never happened. My initial logic padded the states array with `None` to force the updates but failed to pad the `actions` and `rewards` arrays, causing an index mismatch during the return calculation.
**The Fix:** Created a flush loop at the end of the episode that explicitly pads all three buffers evenly: `agent.store_transition(None, None, 0)` for exactly n-1 steps.

### 3. The Large State Space "Infinite Loop" (Classical RL)

**The Problem:** Moving from a 5x5 Gridworld to a 15x15 maze with static obstacles caused the tabular agents to seemingly train forever without completing an episode.
**The Cause:** In a 225-state environment with local minima (walls/corners), a purely random epsilon-greedy walk is highly unlikely to stumble into the goal state.
**The Fix:** Implemented a hard truncation limit (`max_steps=1000`) in the training loops to force the agent to reset if it gets stuck. Additionally, built an `epsilon_decay` mechanism into the agents to transition them from 100% exploration to 1% exploration over the course of training.

### 4. The "Accumulating Trace" Wall Trap (Classical RL)

**The Problem:** The SARSA(n) Forward-View agent solved the maze beautifully, but the SARSA(n) Backward-View agent completely failed to learn a policy, despite the math theoretically being equivalent.
**The Cause:** The backward-view agent was using an **Accumulating Trace**. When the agent got stuck in a corner and took the "Up" action into a wall three times in a row, the trace added those visits together. The -0.1 penalty was multiplied drastically, causing the Q-values for those states to plummet into massive negative numbers and destroying the policy.
**The Fix:** Converted the logic to a **Replacing Trace**. If a state-action pair appears multiple times in the sliding window queue, the code now overrides the old trace and only applies the penalty based on the most recent visit, stabilizing the Q-values.

### 5. PyTorch Computation Graph Memory Leak (Deep RL)

**The Problem:** During DDPG training, memory usage would steadily climb, and training speeds would grind to a halt.
**The Cause:** In the `learn()` method of `DDPGAgent.py`, the target Q-values were being calculated using the target actor and target critic networks without wrapping the forward passes in a `torch.no_grad()` context block. Because of this, PyTorch was building a massive, unnecessary gradient computation graph backward through the frozen target networks on every single batch.
**The Fix:** Wrapped the target calculations in a `with torch.no_grad():` block and fully vectorized the temporal difference target calculation (replacing a slow Python `for` loop) to ensure proper GPU acceleration and prevent memory leaks.

### 6. Time Limits vs. True Terminal States (Deep RL)

**The Problem/Concept:** In the `ShipNavEnv_v1` environment, episodes can end because the ship hit a wall/goal (true termination) or because the maximum time limit was reached (truncation). Treating both as identical `done` flags severely disrupts DRL training.
**The Cause:** If a time limit is treated as a true terminal state, the target Q-value artificially drops to 0 (because the episode is "over"). This teaches the agent that perfectly safe states are highly dangerous simply because the clock ran out, ruining the critic's value estimations.
**The Fix:** Separated the environment returns into `done1` (truncation) and `done2` (termination). In the `DDPGTrain.py` loop, only the true termination flag (`done2`) is passed into the replay buffer's `remember()` method, ensuring the network bootstraps future values correctly when time runs out.

### 7. Replay Buffer RAM Overflow Risk (Deep RL)

**The Problem:** Initializing a deep learning replay buffer with massive placeholder arrays can immediately trigger an Out-Of-Memory (OOM) crash depending on system hardware limits.
**The Cause:** The memory size was dictated solely by an unconstrained parameter passed during agent initialization.
**The Fix:** Enforced strict assertions within the `ReplayBuffer.py` constructor (`assert max_size <= 1000000`) to guarantee storage remains manageable and hardware-reproducible across different machines, directly addressing the strict memory organization requirements for Version 2.

### 8. Did not reach optimal training score (Deep RL)

**The Problem:** The DDPG Agent was unable to perform the required task of reaching the target without collision with obstacles with good efficiency.
**The Cause:** The problem is not with the algorithm itself but with the reward function of the environment that needs to be tuned.
**The Fix:** The fix has not been implemented yet. The new version of the environment will be written in version 3 that will have this problem fixed along with other enhancements.

---
