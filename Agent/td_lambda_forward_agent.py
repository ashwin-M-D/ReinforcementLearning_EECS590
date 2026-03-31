import numpy as np
from collections import defaultdict
import os

class TDLambdaAgent:
    def __init__(self, action_space, learning_rate=0.05, discount_factor=0.99, lam=0.9):
        self.action_space = action_space
        self.lr = learning_rate
        self.gamma = discount_factor
        self.lam = lam
        
        self.v_table = defaultdict(float)
        
        # Memory buffers for the offline episode
        self.states = []
        self.rewards = []

    def _to_key(self, state):
        if isinstance(state, np.ndarray):
            return tuple(state.flatten())
        return state

    def choose_action(self, state):
        return self.action_space.sample()

    def store_transition(self, state, reward):
        self.states.append(self._to_key(state))
        self.rewards.append(reward)

    def update_offline(self):
        T = len(self.states)
        if T == 0: return

        g_lambda_returns = np.zeros(T)
        g_lambda = 0.0 
        
        # 1. Roll backwards to calculate exact lambda-returns
        for t in reversed(range(T)):
            reward = self.rewards[t]
            
            if t == T - 1:
                g_lambda = reward
            else:
                next_state = self.states[t+1]
                # The offline TD(lambda) return formula for V(S)
                g_lambda = reward + self.gamma * ((1 - self.lam) * self.v_table[next_state] + self.lam * g_lambda)
            
            g_lambda_returns[t] = g_lambda
            
        # 2. Apply updates forwards
        for t in range(T):
            s = self.states[t]
            td_error = g_lambda_returns[t] - self.v_table[s]
            self.v_table[s] += self.lr * td_error
            
        self.states.clear()
        self.rewards.clear()

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, dict(self.v_table))