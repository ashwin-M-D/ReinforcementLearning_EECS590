import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def test_td_lambda_forward(model_path, grid_size=15):
    try:
        saved_v = np.load(model_path, allow_pickle=True).item()
        v_table = defaultdict(float, saved_v)
        print(f"Successfully loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Could not find model at {model_path}. Did you train it first?")
        return

    value_grid = np.zeros((grid_size, grid_size))
    for row in range(grid_size):
        for col in range(grid_size):
            value_grid[row, col] = v_table[(row, col)]
            
    plt.figure(figsize=(8, 6))
    plt.title("TD(lambda) Forward: State-Value Function V(S)")
    plt.imshow(value_grid, cmap='magma', interpolation='nearest')
    plt.colorbar(label='Value')
    
    for i in range(0, grid_size, 2):
        for j in range(0, grid_size, 2):
            val = value_grid[i, j]
            if val != 0.0: 
                plt.text(j, i, f"{val:.1f}", ha='center', va='center', color='white', fontsize=7)

    plt.show()

if __name__ == "__main__":
    model_file = "TrainedModels/td_lambda_forward.npy"
    test_td_lambda_forward(model_file, grid_size=15)