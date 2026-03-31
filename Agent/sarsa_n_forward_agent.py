import numpy as np
from collections import defaultdict
import os

class SarsaNAgent:
    def __init__(self, action_space, n_steps=3, learning_rate=0.1, discount_factor=0.99, epsilon=0.1):
        self.action_space = action_space
        self.n = n_steps
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.q_table = defaultdict(lambda: np.zeros(self.action_space.n))
        
        # Rolling buffers for the forward view
        self.states = []
        self.actions = []
        self.rewards = []

    def _to_key(self, state):
        """Converts unhashable numpy arrays to tuples for dictionary keys."""
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        state_key = self._to_key(state) # Convert state
        if np.random.rand() < self.epsilon:
            return self.action_space.sample()
        return np.argmax(self.q_table[state_key]) # Use converted key

    def store_transition(self, state, action, reward):
        # Store the converted key instead of the raw array
        self.states.append(self._to_key(state)) 
        self.actions.append(action)
        self.rewards.append(reward)

    def update(self, done, next_state=None, next_action=None):
        T = len(self.states)
        tau = T - self.n
        
        if tau >= 0:
            G = sum([self.gamma**(i - tau - 1) * self.rewards[i-1] for i in range(tau + 1, min(tau + self.n, T) + 1)])
            
            if not done:
                next_state_key = self._to_key(next_state) # Convert next state
                G += (self.gamma**self.n) * self.q_table[next_state_key][next_action]
            
            update_state = self.states[tau]
            update_action = self.actions[tau]
            
            td_error = G - self.q_table[update_state][update_action]
            self.q_table[update_state][update_action] += self.lr * td_error

    def clear_buffers(self):
        """Clears memory for the next episode."""
        self.states = []
        self.actions = []
        self.rewards = []

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.q_table))