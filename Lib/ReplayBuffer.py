import numpy as np


class ReplayBuffer(object):
    def __init__(self, max_size, input_shape, n_actions):
        assert (
            max_size <= 1000000
        ), "Replay buffer size exceeds safety limits! Reduce max_size to prevent RAM overflow."
        self.mem_size = max_size
        self.mem_cntr = 0
        self.state_memory = np.zeros((self.mem_size, *input_shape))
        self.new_state_memory = np.zeros((self.mem_size, *input_shape))
        self.action_memory = np.zeros((self.mem_size, n_actions))
        self.reward_memory = np.zeros(self.mem_size)
        self.done = np.zeros(self.mem_size, dtype=np.float32)

    def store_transition(self, state, action, reward, state_, done):
        index = self.mem_cntr % self.mem_size
        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.done[index] = done
        self.mem_cntr += 1

    def sample_buffer(self, batch_size):
        max_mem = min(self.mem_cntr, self.mem_size)

        batch = np.random.choice(max_mem, batch_size)

        states = self.state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        states_ = self.new_state_memory[batch]
        done = self.done[batch]

        return states, actions, rewards, states_, done

    def clear_memory(self):
        self.mem_cntr = 0

    def save_buffer(self, filepath):
        """Saves the replay buffer to disk in a compressed format."""
        import os

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        np.savez_compressed(
            filepath,
            states=self.state_memory,
            new_states=self.new_state_memory,
            actions=self.action_memory,
            rewards=self.reward_memory,
            dones=self.done,
            mem_cntr=np.array([self.mem_cntr]),  # Saved as array for consistent loading
        )
        # print(f"Buffer saved successfully to {filepath}")

    def load_buffer(self, filepath):
        """Loads a compressed replay buffer from disk."""
        try:
            data = np.load(filepath)
            self.state_memory = data["states"]
            self.new_state_memory = data["new_states"]
            self.action_memory = data["actions"]
            self.reward_memory = data["rewards"]
            self.done = data["dones"]
            self.mem_cntr = data["mem_cntr"][0]
            print(f"... loaded replay buffer with {self.mem_cntr} transitions ...")
        except FileNotFoundError:
            print(
                f"Warning: No buffer found at {filepath}. Starting with empty memory."
            )


class RecurrentReplayBuffer:
    def __init__(self, max_size, input_shape, n_actions, seq_len=5):
        self.mem_size = max_size
        self.mem_cntr = 0
        self.seq_len = seq_len
        self.input_shape = input_shape

        # Memory arrays
        self.state_memory = np.zeros((self.mem_size, *input_shape), dtype=np.float32)
        self.new_state_memory = np.zeros(
            (self.mem_size, *input_shape), dtype=np.float32
        )
        self.action_memory = np.zeros((self.mem_size, n_actions), dtype=np.float32)
        self.reward_memory = np.zeros(self.mem_size, dtype=np.float32)
        self.terminal_memory = np.zeros(self.mem_size, dtype=np.bool_)

    def store_transition(self, state, action, reward, state_, done):
        index = self.mem_cntr % self.mem_size

        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.terminal_memory[index] = done

        self.mem_cntr += 1

    def sample_buffer(self, batch_size):
        # Valid indices must be >= seq_len to have enough history
        max_mem = min(self.mem_cntr, self.mem_size)

        # We can't sample indices less than seq_len
        if max_mem < self.seq_len:
            raise ValueError("Not enough memory to sample sequences")

        # Select random ending points for the sequences
        # Ensure we don't pick indices that wrap around the buffer
        valid_indices = []
        possible_indices = np.random.choice(
            max_mem, batch_size * 2, replace=True
        )  # Over-sample

        for idx in possible_indices:
            if idx >= self.seq_len:
                # Basic check: Ensure no "done" flags in the middle of the sequence
                # slice: [idx-seq_len : idx]
                if not np.any(self.terminal_memory[idx - self.seq_len : idx - 1]):
                    valid_indices.append(idx)
            if len(valid_indices) == batch_size:
                break

        batch_indices = np.array(valid_indices)

        # Construct Sequences
        # Shape: (Batch, Seq_Len, Obs_Dim)
        state_batch = np.zeros((batch_size, self.seq_len, *self.input_shape))
        new_state_batch = np.zeros((batch_size, self.seq_len, *self.input_shape))

        for i, idx in enumerate(batch_indices):
            # Retrieve history [t-seq_len : t]
            state_batch[i] = self.state_memory[idx - self.seq_len : idx]
            new_state_batch[i] = self.new_state_memory[idx - self.seq_len : idx]

        action_batch = self.action_memory[batch_indices - 1]  # Action taken at t-1
        reward_batch = self.reward_memory[batch_indices - 1]
        terminal_batch = self.terminal_memory[batch_indices - 1]

        return state_batch, action_batch, reward_batch, new_state_batch, terminal_batch
