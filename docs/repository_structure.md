# Repository Structure and Usage Guide

This document outlines the architecture of the codebase for the EECS 590 Version 3 Reinforcement Learning project. It is designed to help users navigate the modular directories and understand how to train, test, and evaluate the different agents.

---

## Directory Layout

```text
📦 EECS-590-RL-Project
 ┣ 📂 Agent/                  # Agent class definitions (Classical & Deep)
 ┣ 📂 Environment/            # Custom OpenAI Gymnasium environments
 ┣ 📂 Lib/                    # Deep RL math and memory utilities
 ┣ 📂 Networks/               # PyTorch neural network architectures
 ┣ 📂 TrainedModels/          # Saved model weights
 ┣ 📂 docs/                   # Project documentation
 ┣ 📂 utils/                  # Visualization tools
 ┣ 📜 DDPG_Test.py            # DDPG testing script
 ┣ 📜 DDPG_Train.py           # DDPG training script
 ┣ 📜 LSTM_DDPG_Test.py       # LSTM-DDPG testing script
 ┣ 📜 LSTM_DDPG_Train.py      # LSTM-DDPG training script
 ┣ 📜 README.md               # Main project overview and setup instructions
 ┗ 📜 uv.lock                 # UV package manager dependency lockfile
 ┗ 📜 pyproject.toml          # Python Packages list utilised by UV
 ┗ 📜 .python-version         # Python version file
 ┗ 📜 .gitignore              # gitignore file
```

---

## Module Overview

### 1. `Agent/`

Contains the core logic for all decision-making entities. The Deep RL agent acts as an orchestrator for PyTorch networks.

* **Standard DDPG implementation:** `DDPGAgent.py`
* **LSTM-DDPG implementation:** `LSTMAgent.py`

### 2. `Environment/`

Contains a custom MDP formulation conforming to the modern `gymnasium` API standard.

* `ShipNavEnv_v2.py`: A continuous-state, continuous-action simulator for Unmanned Surface Vehicles (USV), featuring static and dynamic polygon obstacle collision detection and lidar observation spaces.

### 3. Deep RL Infrastructure (`Lib/` & `Networks/`)

* `Lib/ReplayBuffer.py`: Handles experience storage and batch sampling, with strict RAM overflow assertions.
* `Lib/Noise.py`: Implements the Ornstein-Uhlenbeck (OU) Action Noise process to guarantee temporally correlated exploration for the deterministic actor.
* `Networks/DDPGNetworks.py`: Contains the PyTorch `nn.Module` definitions for the continuous Actor and Critic Multi-Layer Perceptrons.
* `Networks/LSTMNetworks.py`: Contains the PyTorch `nn.Module` definitions for the continuous Actor and Critic LSTM implementations.

### 4. `TrainedModels/`

Contains the resultant files from training. These agent files have been pretrained for 10,000 episodes. The individual directories also contain an image file that showcases the reward trend over training episodes

---

## Usage Guide

All scripts should be executed from the root directory using the `uv run` command to ensure the correct virtual environment is utilized.

### Part 1: Deep Reinforcement Learning (DDPG)

**To Train the DDPG Agent:**
The training script will automatically load previous checkpoints if they exist to resume training. It saves model weights and `.pkl` score histories.

```bash
uv run DDPG_Train.py
```

**To Test the DDPG Agent:**
This script loads the frozen Actor network and executes it in the environment.

```bash
uv run DDPG_Test.py
```

### Part 2: Temporal-Assisted Deep Reinforcement Learning (LSTM-DDPG)

**To Train the LSTM-DDPG Agent:**
Similar to DDPG, the training script will automatically load previous checkpoints if they exist to resume training. It saves model weights and `.pkl` score histories.

```bash
uv run LSTM_DDPG_Train.py
```

**To Test the LSTM-DDPG Agent:**
Once again, similar to DDPG, this script loads the frozen Actor network and executes it in the environment.

```bash
uv run LSTM_DDPG_Test.py
```

### Part 3: Deep RL Utility Scripts

**Reward Trend Visualisation Script**
This script generates a plot that visualises the reward trend during training. Visualising this allows us to anticipate the stability of the trained model.

```bash
uv run reward_viewer.py
```

Make sure that the self explainatory parameters are set correctly within the script to generate the plot for the intended model.
