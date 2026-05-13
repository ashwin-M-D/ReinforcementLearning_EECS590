# EECS 590: Reinforcement Learning

This repository holds the code for the project for my course EECS 590: Reinforcement Learning at the University of North Dakota, Spring 2026.

## Environment Specifications and Setup

The code in this project is written in python. UV has been used as the package manager for this project to maintain reproducibility. The required files are available within this repository to recreate the python environment that I used.

You can find documentation on how to use UV <a href="https://docs.astral.sh/uv/">here</a>.

The deep learning python package used in this project is pytorch. This uv environment does not install pytorch by default but needs to be specified during environment setup as mentioned below.

Here is the basics required to setup UV and install this python environment.

On windows run the following within powershell:

    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

On MacOS or Linux, run the following in the terminal:

    curl -LsSf https://astral.sh/uv/install.sh | sh

or if you do not have curl installed on your machine, then run:

    wget -qO- https://astral.sh/uv/install.sh | sh

This installs UV on your system.

To setup the environment for this project, in your powershell/terminal instance, change directory to this project's root directory. Then run one of the following commands.

For pytorch without Nvidia GPU support (If your system does not have a Nvidia GPU), run the following command.

    uv sync --extra cpu

For pytorch with Nivida GPU support (If your system has a Nvidia GPU), run the following command. This installs CUDA dependancies as well.

    uv sync --extra cu128

This will create a virtual environment and install the required packages for this project.

To run any of the scripts within this project, as long as you are in the root directory of this project within your terminal instance you can run:

    uv run ./<The python file you wish to run>

This makes sure that the right python environment is used automatically. The virtual environment will be located within the root directory so it can be used as any other *venv* environment as well.

---

## Version 3: DDPG (Deep Deterministic Policy Gradient) and LSTM based DDPG implementations for Unmanned Surface Vessel Navigation

Version 3 is the final submission of my work for this course. I have created a realistic environment for Unmanned Surface Vessel (USV) Navigation using the gymnasium template and have trained two different models on this environment.

This environment is an upgrade from the original environment showcased in Version 2. This version takes generates lidar data that the USV sees and reports it as the observation along with some other information. It also adds dynamic obstacles that move in a random but predictable pattern that the USV must avoid in order to reach the target.

### 1. DDPG (Deep Deterministic Policy Gradient)

This is a standard implementation of DDPG from scratch similar to the implementation introduced in version 2.

### 2. LSTM based DDPG

This implementation modifies the actor and critic networks of the DDPG algorithm to have lstm layers within it. I found that the model's performance increases greatly with this implementation.

### Explaination of changes made

This version of the code is meant to be a clean implementation of this project, which is why majority of the files in version 2 have been removed or modified heavily. To view the files from earlier versions, please feel free to check the earlier commits. The versions have been labeled within the commits.

The documentation is also heavily modified to explain version 3 clearly. Changing to an earlier commit will showcase the documentation from the previous versions.

### Disclaimer

This version of the code is part of a larger project I am currently working on. The paper is yet to be published.

---

## Version 2: Classical RL & Deep Reinforcement Learning

Version 2 upgrades the repository to handle complex MDP formulations through a combination of classical tabular algorithms and modern continuous Deep Reinforcement Learning methods.

### 1. Classical Algorithms (Gridworld V2)

A 15x15 Gridworld featuring static obstacles was utilized to test unknown MDP formulations. Implementations include:

* **Q-Learning** (Off-policy TD Control)
* **SARSA(n)** (Forward-View and Backward-View variants)
* **SARSA(lambda)** (Forward-View Offline and Backward-View variants)
* **TD(n)** & **TD(lambda)** (Value Prediction)

### 2. Deep Reinforcement Learning (Unmanned Ship Navigation)

For the Deep RL requirement, a custom `ShipNavEnv_v1` environment was engineered to simulate Unmanned Surface Vehicle (USV) navigation. The environment challenges the agent to navigate to a target while avoiding procedurally generated polygonal obstacles and compensating for dynamic ocean currents.

### Algorithm Justification: Deep Deterministic Policy Gradient (DDPG)

To solve the `ShipNavEnv_v1`, I selected **DDPG (Deep Deterministic Policy Gradient)**.

**Justification & Trade-off Analysis:**

* **Continuous Action Spaces:** USV navigation fundamentally requires continuous, granular control over throttle and rudder angles. Algorithms like **DQN** cannot handle continuous bounds `[-1.0, 1.0]` without heavily discretizing the outputs, resulting in jerky, unoptimized steering. DDPG natively outputs exact floating-point actions, making it strictly superior to value-based methods for physical control.

* **Deterministic vs. Stochastic:** Unlike algorithms like **REINFORCE** or **PPO** which learn a stochastic probability distribution over actions, DDPG is an off-policy actor-critic algorithm that learns a purely deterministic policy. For robotic navigation where exact heading angles are required to chart a course through tight obstacles, determinism allows the ship to lock onto the optimal trajectory.

* **Managing Trade-offs:** DDPG's primary weakness compared to modern counterparts like **TD3** or **SAC** is its susceptibility to overestimating Q-values and getting stuck in local optima. To manage this trade-off, I implemented an **Ornstein-Uhlenbeck (OU) Action Noise** process. Because ship momentum is temporally correlated (a ship cannot instantly turn 180 degrees), OU noise provides temporally correlated exploration, allowing the agent to gracefully explore new paths rather than jittering randomly, effectively mitigating DDPG's brittleness while retaining its powerful continuous control capabilities.

---

## Version 1: Dynamic Programming & Monte Carlo

This version has a gridworld environment setup to test Dynamic Programming with Policy Iteration and Value Iteration. I also worked on solving the environment using the Monte Carlo method.

The train and test files are in the root directory. Models have been pretrained and the files can be found in the TrainedModels directory. To test these models, run the test files directly. If you run the training scripts, the pretrained models will be overwritten.
