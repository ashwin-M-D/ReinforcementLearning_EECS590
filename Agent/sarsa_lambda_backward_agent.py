import numpy as np
from collections import defaultdict
import os

class SarsaLambdaAgent:
    def __init__(self, action_space, learning_rate=0.1, discount_factor=0.99, epsilon=0.1, trace_decay=0.9):
        self.action_space = action_space
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.lam = trace_decay 
        
        self.q_table = defaultdict(lambda: np.zeros(self.action_space.n))
        self.e_table = defaultdict(lambda: np.zeros(self.action_space.n))
    
    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        state_key = self._to_key(state) # Convert state
        if np.random.rand() < self.epsilon:
            return self.action_space.sample()
        return np.argmax(self.q_table[state_key]) # Use converted key

    def update(self, state, action, reward, next_state, next_action, done):
        state_key = self._to_key(state)             # Convert state
        next_state_key = self._to_key(next_state)   # Convert next state
        
        td_target = reward + self.gamma * self.q_table[next_state_key][next_action] * (not done)
        td_error = td_target - self.q_table[state_key][action]
        
        # Use the converted state_key for updating traces and tables
        self.e_table[state_key][action] += 1.0 
        
        for s in list(self.q_table.keys()):
            for a in range(self.action_space.n):
                self.q_table[s][a] += self.lr * td_error * self.e_table[s][a]
                self.e_table[s][a] *= self.gamma * self.lam

    def reset_traces(self):
        """Must be called at the start of every episode."""
        self.e_table.clear()

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.q_table))