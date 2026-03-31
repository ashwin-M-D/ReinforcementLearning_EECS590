import json
import os
from datetime import datetime

def log_hyperparameters(file_loc, agent_params, env_params, algorithm="DDPG"):
    """
    Saves the training hyperparameters to a JSON file for strict reproducibility.
    """
    os.makedirs(file_loc, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_data = {
        "timestamp": timestamp,
        "algorithm": algorithm,
        "agent_parameters": agent_params,
        "environment_parameters": env_params
    }
    
    file_path = os.path.join(file_loc, f"hyperparameters_{timestamp}.json")
    
    with open(file_path, "w") as f:
        json.dump(log_data, f, indent=4)
        
    print(f"[INFO] Hyperparameters successfully logged to: {file_path}")