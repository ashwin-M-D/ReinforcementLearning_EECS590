import torch as T
import numpy as np
import matplotlib.pyplot as plt
from Environment.ShipNavEnv_v1 import ShipNavEnv
from Agent.DDPGAgent import DDPGAgent

def compute_saliency():
    env = ShipNavEnv()
    
    # Initialize agent matching your test script parameters
    agent = DDPGAgent(
        alpha=0.001, beta=0.001, tau=0.005, batch_size=256,
        layer1_size=512, layer2_size=512,
        input_dims=[env.observation_space.shape[0]],
        n_actions=env.action_space.shape[0],
        env=env,
        FileLoc="./TrainedModels/ddpg"
    )
    
    print("Loading Actor Checkpoint...")
    agent.load_models()
    agent.actor.eval() # Ensure we are in evaluation mode
    
    # Get a random environmental state
    obs, _ = env.reset()
    
    # Convert to PyTorch tensor and strictly require gradients for the INPUT
    state_tensor = T.tensor(obs, dtype=T.float).to(agent.actor.device)
    state_tensor.requires_grad_(True)
    
    # Forward pass through the Actor network
    actions = agent.actor(state_tensor)
    
    # We want to see what features affect the Rudder (Steering) the most.
    # Assuming action[1] is the rudder/steering command based on your env.
    rudder_action = actions[1]
    
    # Calculate the gradient of the rudder action with respect to the input state
    rudder_action.backward()
    
    # Extract the absolute values of the gradients (magnitude of influence)
    saliency_weights = np.abs(state_tensor.grad.cpu().numpy())
    
    # Create readable labels for the 19 features in your observation space
    feature_labels = [
        "Obs 1 X", "Obs 1 Y", "Obs 2 X", "Obs 2 Y", "Obs 3 X", "Obs 3 Y",
        "Obs 4 X", "Obs 4 Y", "Obs 5 X", "Obs 5 Y",
        "Target X", "Target Y", 
        "Ship X", "Ship Y", 
        "Heading", "Ang Speed", "Speed", 
        "Ocean Dir", "Ocean Speed"
    ]
    
    # Plotting the Saliency Map
    plt.figure(figsize=(12, 6))
    plt.bar(feature_labels, saliency_weights, color='coral', edgecolor='black')
    plt.title("DDPG Actor Saliency: Feature Importance for Steering Decision", fontsize=14)
    plt.ylabel("Gradient Magnitude (Absolute Influence)", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    save_path = "./TrainedModels/ddpg/saliency_map.png"
    plt.savefig(save_path)
    print(f"[SUCCESS] Saliency map generated and saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    compute_saliency()