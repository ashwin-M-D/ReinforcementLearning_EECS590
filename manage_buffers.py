import argparse
import numpy as np
import os

def inspect_buffer(filepath):
    """Loads a compressed replay buffer and prints its exact memory footprint."""
    if not os.path.exists(filepath):
        print(f"Error: Could not find buffer at {filepath}")
        return
        
    data = np.load(filepath)
    mem_cntr = data['mem_cntr'].item()
    max_size = len(data['states'])
    
    print(f"\n--- Buffer Inspection: {filepath} ---")
    print(f"Total Capacity: {max_size} transitions")
    print(f"Current Usage:  {mem_cntr} transitions ({(mem_cntr/max_size)*100:.2f}%)")
    
    # Calculate rough RAM footprint in Megabytes
    total_bytes = sum(data[k].nbytes for k in data.files)
    print(f"File Size:      {total_bytes / (1024 * 1024):.2f} MB")
    print("-" * 40 + "\n")

def shrink_buffer(input_path, output_path, new_max_size):
    """Truncates an oversized replay buffer to free up RAM."""
    data = np.load(input_path)
    mem_cntr = data['mem_cntr'].item()
    
    if new_max_size >= len(data['states']):
        print("Error: Target size is larger than or equal to current capacity.")
        return
        
    # Determine how many real transitions we actually have to keep
    transitions_to_keep = min(mem_cntr, new_max_size)
    
    # Slice the arrays to the new size, keeping the most recent data
    start_idx = max(0, mem_cntr - transitions_to_keep)
    
    shrunk_data = {
        'states': data['states'][start_idx:mem_cntr],
        'actions': data['actions'][start_idx:mem_cntr],
        'rewards': data['rewards'][start_idx:mem_cntr],
        'new_states': data['new_states'][start_idx:mem_cntr],
        'dones': data['dones'][start_idx:mem_cntr],
        'mem_cntr': transitions_to_keep
    }
    
    np.savez_compressed(output_path, **shrunk_data)
    print(f"[SUCCESS] Shrunk buffer saved to {output_path} with capacity {new_max_size}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage DRL Replay Buffers to prevent RAM overflow.")
    
    parser.add_argument("action", choices=["inspect", "shrink"], help="Action to perform on the buffer.")
    parser.add_argument("--input", type=str, required=True, help="Path to the input .npz buffer file.")
    parser.add_argument("--output", type=str, help="Path to save the modified buffer (required for shrink).")
    parser.add_argument("--size", type=int, help="New maximum size for the buffer (required for shrink).")
    
    args = parser.parse_args()
    
    if args.action == "inspect":
        inspect_buffer(args.input)
    elif args.action == "shrink":
        if not args.output or not args.size:
            print("Error: --output and --size are required when shrinking a buffer.")
        else:
            shrink_buffer(args.input, args.output, args.size)