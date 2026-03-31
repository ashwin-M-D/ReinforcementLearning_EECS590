# Repository Structure and Usage Guide

This document outlines the architecture of the codebase for the EECS 590 Version 2 Reinforcement Learning project. It is designed to help users navigate the modular directories and understand how to train, test, and evaluate the different agents.

---

## Directory Layout

```text
📦 EECS-590-RL-Project
 ┣ 📂 Agent/                  # Agent class definitions (Classical & Deep)
 ┣ 📂 Environment/            # Custom OpenAI Gymnasium environments
 ┣ 📂 Lib/                    # Deep RL math and memory utilities
 ┣ 📂 Networks/               # PyTorch neural network architectures
 ┣ 📂 TrainedModels/          # Saved model weights, Q-tables, and JSON logs
 ┣ 📂 docs/                   # Project documentation
 ┣ 📂 utils/                  # Logging and visualization tools
 ┣ 📜 DDPGTest.py             # Deep RL testing script
 ┣ 📜 DDPGTrain.py            # Deep RL training script
 ┣ 📜 manage_buffers.py       # CLI tool for DRL memory management
 ┣ 📜 visualize_saliency.py   # Neural network feature attribution visualizer
 ┣ 📜 train_*.py              # Individual training scripts for classical tabular agents
 ┣ 📜 test_*.py               # Individual testing/visualization scripts for classical agents
 ┣ 📜 README.md               # Main project overview and setup instructions
 ┗ 📜 uv.lock                 # UV package manager dependency lockfile
 ┗ 📜 pyproject.toml          # Python Packages list utilised by UV
 ┗ 📜 .python-version         # Python version file
 ┗ 📜 .gitignore              # gitignore file
```

---

## Module Overview

### 1. `Agent/`

Contains the core logic for all decision-making entities. The classical algorithms are built using standard Python `defaultdict` structures for tabular learning, while the Deep RL agent acts as an orchestrator for PyTorch networks.

* **Classical Control:** `q_learning_agent.py`, `sarsa_n_forward_agent.py`, `sarsa_n_backward_agent.py`, `sarsa_lambda_forward_agent.py`, `sarsa_lambda_backward_agent.py`
* **Classical Prediction:** `td_n_forward_agent.py`, `td_n_backward_agent.py`, `td_lambda_forward_agent.py`, `td_lambda_backward_agent.py`
* **Deep RL:** `DDPGAgent.py`

### 2. `Environment/`

Contains the custom MDP formulations conforming to the modern `gymnasium` API standard.

* `gridworld.py`: A simple 5x5 occupancy grid with no obstacles used in version 1.
* `gridworld_v2.py`: A 15x15 discrete occupancy grid with static obstacles used for tabular methods.
* `ShipNavEnv_v1.py`: A continuous-state, continuous-action simulator for Unmanned Surface Vehicles (USV), featuring dynamic ocean currents and polygon obstacle collision detection.

### 3. Deep RL Infrastructure (`Lib/` & `Networks/`)

* `Lib/ReplayBuffer.py`: Handles experience storage and batch sampling, with strict RAM overflow assertions.
* `Lib/Noise.py`: Implements the Ornstein-Uhlenbeck (OU) Action Noise process to guarantee temporally correlated exploration for the deterministic actor.
* `Networks/DDPGNetworks.py`: Contains the PyTorch `nn.Module` definitions for the continuous Actor and Critic Multi-Layer Perceptrons.

---

## Usage Guide

All scripts should be executed from the root directory using the `uv run` command to ensure the correct virtual environment is utilized.

### Part 1: Classical Tabular Methods

The classical algorithms operate on the discrete `gridworld.py` environment. Training scripts are strictly separated from testing scripts.

**To Train an Agent:**
Run the corresponding train script. This will automatically instantiate the environment, run the episodic loop (with truncation limits and epsilon decay), and save the converged `.npy` table to `TrainedModels/`.

```bash
uv run train_sarsa_lambda_backward.py
```

**To Evaluate an Agent:**

* **Control Agents (Q-Learning, SARSA):** Run their test scripts to watch the agent greedily exploit its learned Q-table to navigate the maze step-by-step.

  ```bash
  uv run test_sarsa_lambda_backward.py
  ```

* **Prediction Agents (TD):** Because TD methods only evaluate a fixed random policy and learn V(S), they cannot "play" the game. Running their test scripts will generate a Matplotlib heatmap proving the state-value function was calculated correctly.

  ```bash
  uv run test_td_lambda_backward.py
  ```

### Part 2: Deep Reinforcement Learning (DDPG)

The Deep RL model operates on the continuous `ShipNavEnv_v1.py` environment.

**To Train the DDPG Agent:**
The training script will automatically load previous checkpoints if they exist to resume training. It saves model weights, `.pkl` loss/score histories, and a `.json` hyperparameter log every 25 episodes.

```bash
uv run DDPGTrain.py
```

**To Test the DDPG Agent:**
This script loads the frozen Actor network and executes it in the environment. Set `SaveAnim=True` within the script to save frame-by-frame PNGs of the trajectory.

```bash
uv run DDPGTest.py
```

### Part 3: Deep RL Utility Scripts

These tools manage the hardware and explainability footprint of the deep learning pipeline.

**Replay Buffer Management CLI:**
Used to inspect or shrink large `.npz` replay buffers to prevent Out-Of-Memory (OOM) crashes.

```bash
# To check buffer size and RAM footprint
uv run manage_buffers.py inspect --input data/my_buffer.npz

# To truncate an oversized buffer to a safe capacity
uv run manage_buffers.py shrink --input data/my_buffer.npz --output data/shrunk_buffer.npz --size 250000
```

**Saliency Map Generation:**
Used to interpret the DDPG Actor network. This script performs a backward pass on the input observation tensor to calculate gradient-based feature attribution, generating a bar chart of what the drone was "paying attention to" when deciding its steering angle.

```bash
uv run visualize_saliency.py
```
