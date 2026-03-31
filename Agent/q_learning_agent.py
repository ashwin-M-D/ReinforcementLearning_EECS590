import numpy as np
from collections import defaultdict
import os

class QLearningAgent:
    def __init__(self, action_space, learning_rate=0.1, discount_factor=0.99, 
            epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.action_space = action_space
        self.lr = learning_rate
        self.gamma = discount_factor
        
        # Epsilon decay parameters
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay_rate = epsilon_decay
        
        self.q_table = defaultdict(lambda: np.zeros(self.action_space.n))

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        state_key = self._to_key(state)
        
        # Exploration
        if np.random.rand() < self.epsilon:
            return self.action_space.sample()
            
        # Exploitation with random tie-breaking
        q_values = self.q_table[state_key]
        max_val = np.max(q_values)
        best_actions = np.where(q_values == max_val)[0]
        return np.random.choice(best_actions)

    def update(self, state, action, reward, next_state, done):
        state_key = self._to_key(state)
        next_state_key = self._to_key(next_state)
        
        # Off-policy Q-Learning Update: Uses the absolute best action for the next state
        best_next_q = np.max(self.q_table[next_state_key])
        
        td_target = reward + self.gamma * best_next_q * (not done)
        td_error = td_target - self.q_table[state_key][action]
        
        self.q_table[state_key][action] += self.lr * td_error

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay_rate

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.q_table))