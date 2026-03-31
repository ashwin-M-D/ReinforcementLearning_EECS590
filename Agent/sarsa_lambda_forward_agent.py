import numpy as np
from collections import defaultdict
import os

class SarsaLambdaAgent:
    def __init__(self, action_space, learning_rate=0.1, discount_factor=0.99, epsilon=0.1, lam=0.9):
        self.action_space = action_space
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.lam = lam
        
        self.q_table = defaultdict(lambda: np.zeros(self.action_space.n))
        
        # Memory buffers for the offline episode
        self.states = []
        self.actions = []
        self.rewards = []

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        state_key = self._to_key(state)
        if np.random.rand() < self.epsilon:
            return self.action_space.sample()
            
        # Tie-breaking argmax: Find all actions that share the max value and pick one randomly
        q_values = self.q_table[state_key]
        max_val = np.max(q_values)
        best_actions = np.where(q_values == max_val)[0]
        return np.random.choice(best_actions)

    def store_transition(self, state, action, reward):
        self.states.append(self._to_key(state))
        self.actions.append(action)
        self.rewards.append(reward)

    def update_offline(self):
        """Calculates the exact lambda-return working backwards, then updates."""
        T = len(self.states)
        if T == 0: return

        # Array to hold the lambda returns for each step in the episode
        g_lambda_returns = np.zeros(T)
        g_lambda = 0.0 
        
        # 1. Calculate the returns recursively from the end of the episode
        for t in reversed(range(T)):
            reward = self.rewards[t]
            
            if t == T - 1:
                # Terminal step: The future return is 0
                g_lambda = reward
            else:
                next_state = self.states[t+1]
                next_action = self.actions[t+1]
                next_q = self.q_table[next_state][next_action]
                
                # Recursive offline lambda-return formula
                g_lambda = reward + self.gamma * ((1 - self.lam) * next_q + self.lam * g_lambda)
            
            g_lambda_returns[t] = g_lambda
            
        # 2. Apply the updates to the Q-table
        for t in range(T):
            s = self.states[t]
            a = self.actions[t]
            td_error = g_lambda_returns[t] - self.q_table[s][a]
            self.q_table[s][a] += self.lr * td_error
            
        # Clear buffers for the next episode
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.q_table))