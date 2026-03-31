import numpy as np
from collections import defaultdict
import os

class TDNAgent:
    def __init__(self, action_space, n_steps=3, learning_rate=0.05, discount_factor=0.99):
        self.action_space = action_space
        self.n = n_steps
        self.lr = learning_rate
        self.gamma = discount_factor
        
        # 1D Value table instead of a 2D Q-table
        self.v_table = defaultdict(float)
        
        # Rolling buffers (Actions are no longer needed for V(S) updates)
        self.states = []
        self.rewards = []

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        # We are evaluating a fixed, uniform random policy
        return self.action_space.sample()

    def store_transition(self, state, reward):
        self.states.append(self._to_key(state))
        self.rewards.append(reward)

    def update(self, done, next_state=None):
        T = len(self.states)
        tau = T - self.n
        
        if tau >= 0:
            # Calculate the n-step return
            G = sum([self.gamma**(i - tau - 1) * self.rewards[i-1] for i in range(tau + 1, min(tau + self.n, T) + 1)])
            
            if not done:
                next_state_key = self._to_key(next_state)
                G += (self.gamma**self.n) * self.v_table[next_state_key]
            
            update_state = self.states[tau]
            
            # TD Error and Update for V(S)
            td_error = G - self.v_table[update_state]
            self.v_table[update_state] += self.lr * td_error

    def clear_buffers(self):
        self.states = []
        self.rewards = []

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.v_table))