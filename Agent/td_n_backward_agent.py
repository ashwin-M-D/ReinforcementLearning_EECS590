import numpy as np
from collections import defaultdict, deque
import os

class TDNAgent:
    def __init__(self, action_space, n_steps=3, learning_rate=0.05, discount_factor=0.99):
        self.action_space = action_space
        self.n = n_steps
        self.lr = learning_rate
        self.gamma = discount_factor
        
        self.v_table = defaultdict(float)
        
        # Sliding window queue for the n-cutoff trace
        self.trace_queue = deque(maxlen=self.n)

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        # Uniform random policy for evaluation
        return self.action_space.sample()

    def update(self, state, reward, next_state, done):
        state_key = self._to_key(state)
        next_state_key = self._to_key(next_state)
        
        # 1-step TD Target
        td_target = reward + self.gamma * self.v_table[next_state_key] * (not done)
        td_error = td_target - self.v_table[state_key]
        
        # Add current state to the front of the trace queue
        self.trace_queue.appendleft(state_key)
        
        # Applying the Replacing Trace logic
        e_table = {}
        for k, s in enumerate(self.trace_queue):
            if s not in e_table:
                e_table[s] = self.gamma ** k
                
        for s, trace_val in e_table.items():
            self.v_table[s] += self.lr * td_error * trace_val

    def reset_traces(self):
        self.trace_queue.clear()

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.v_table))