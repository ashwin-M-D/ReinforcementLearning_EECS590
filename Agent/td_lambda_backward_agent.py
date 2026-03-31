import numpy as np
from collections import defaultdict
import os

class TDLambdaAgent:
    def __init__(self, action_space, learning_rate=0.05, discount_factor=0.99, trace_decay=0.9):
        self.action_space = action_space
        self.lr = learning_rate
        self.gamma = discount_factor
        self.lam = trace_decay
        
        self.v_table = defaultdict(float)
        self.e_table = defaultdict(float)

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        # Evaluating a fixed, uniform random policy
        return self.action_space.sample()

    def update(self, state, reward, next_state, done):
        state_key = self._to_key(state)
        next_state_key = self._to_key(next_state)
        
        # 1-step TD Target for V(S)
        td_target = reward + self.gamma * self.v_table[next_state_key] * (not done)
        td_error = td_target - self.v_table[state_key]
        
        # Replacing Trace implementation for V(S)
        self.e_table[state_key] = 1.0 
        
        # Broadcast error backward
        for s in list(self.v_table.keys()):
            self.v_table[s] += self.lr * td_error * self.e_table[s]
            self.e_table[s] *= self.gamma * self.lam

    def reset_traces(self):
        self.e_table.clear()

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.v_table))