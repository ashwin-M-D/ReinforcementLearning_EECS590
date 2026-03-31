import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def test_td_lambda_backward(model_path, grid_size=15):
    try:
        saved_v = np.load(model_path, allow_pickle=True).item()
        v_table = defaultdict(float, saved_v)
        print(f"Successfully loaded model from {model_path}")
    except FileNotFoundError:
        print(f"Error: Could not find model at {model_path}. Did you train it first?")
        return

    # Create an empty grid for the heatmap
    value_grid = np.zeros((grid_size, grid_size))
    
    for row in range(grid_size):
        for col in range(grid_size):
            state_key = (row, col)
            value_grid[row, col] = v_table[state_key]
            
    # Plotting the Value Heatmap
    plt.figure(figsize=(8, 6))
    plt.title("TD(lambda) Backward: State-Value Function V(S)")
    plt.imshow(value_grid, cmap='magma', interpolation='nearest')
    plt.colorbar(label='Value')
    
    # Annotate the grid with the learned values
    for i in range(0, grid_size, 2):
        for j in range(0, grid_size, 2):
            val = value_grid[i, j]
            if val != 0.0: 
                plt.text(j, i, f"{val:.1f}", ha='center', va='center', color='white', fontsize=7)

    plt.show()

if __name__ == "__main__":
    model_file = "TrainedModels/td_lambda_backward.npy"
    test_td_lambda_backward(model_file, grid_size=15)