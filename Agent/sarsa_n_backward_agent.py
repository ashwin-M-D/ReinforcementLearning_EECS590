import numpy as np
from collections import defaultdict, deque
import os

class SarsaNAgent:
    def __init__(self, action_space, n_steps=3, learning_rate=0.1, discount_factor=0.99, epsilon=0.1):
        self.action_space = action_space
        self.n = n_steps
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        
        self.q_table = defaultdict(lambda: np.zeros(self.action_space.n))
        
        # A sliding window queue to enforce the n-cutoff trace
        self.trace_queue = deque(maxlen=self.n)

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        state_key = self._to_key(state)
        if np.random.rand() < self.epsilon:
            return self.action_space.sample()
        return np.argmax(self.q_table[state_key])

    def update(self, state, action, reward, next_state, next_action, done):
        state_key = self._to_key(state)
        next_state_key = self._to_key(next_state)
        
        td_target = reward + self.gamma * self.q_table[next_state_key][next_action] * (not done)
        td_error = td_target - self.q_table[state_key][action]
        
        # Add current step to the front of the trace queue
        self.trace_queue.appendleft((state_key, action))
        
        # Apply the TD error only to the last n steps in the queue
        # The trace decays by gamma for each step back in time
        e_table = defaultdict(float)
        for k, (s, a) in enumerate(self.trace_queue):
            e_table[(s, a)] += self.gamma ** k
            
        for (s, a), trace_val in e_table.items():
            self.q_table[s][a] += self.lr * td_error * trace_val

    def reset_traces(self):
        self.trace_queue.clear()

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.q_table))