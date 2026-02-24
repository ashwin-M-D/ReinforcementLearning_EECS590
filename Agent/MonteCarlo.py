import numpy as np

class MonteCarloAgent:
    """
    A Model-Free agent that uses On-Policy First-Visit Monte Carlo Control.
    Learns by interacting with the environment rather than using a predefined model.
    """
    def __init__(self, env, gamma=0.99, epsilon=0.1, max_steps=100):
        self.env = env
        self.size = env.size
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_steps = max_steps # Prevents infinite loops during random exploration
        
        # Q-table: mapping state (row, col) to action values (4 actions)
        self.Q = np.zeros((self.size, self.size, 4))
        
        # Keep track of the number of visits for the incremental mean calculation
        self.N = np.zeros((self.size, self.size, 4))
        
        # Final deterministic policy extracted for testing
        self.policy = np.zeros((self.size, self.size), dtype=int)

    def _generate_episode(self):
        """Plays one full episode using an epsilon-greedy policy."""
        episode = []
        state_arr, _ = self.env.reset()
        state = tuple(state_arr)
        
        for _ in range(self.max_steps):
            # Epsilon-greedy action selection
            if np.random.rand() < self.epsilon:
                action = self.env.action_space.sample() # Explore
            else:
                action = np.argmax(self.Q[state])       # Exploit
            
            next_state_arr, reward, terminated, truncated, _ = self.env.step(action)
            next_state = tuple(next_state_arr)
            
            # Store experience
            episode.append((state, action, reward))
            state = next_state
            
            if terminated:
                break
                
        return episode

    def solve(self, num_episodes=5000):
        """Runs the Monte Carlo Control algorithm over a number of episodes."""
        print(f"Starting Monte Carlo Training for {num_episodes} episodes...")
        
        for ep in range(num_episodes):
            episode = self._generate_episode()
            
            G = 0 # Cumulative reward (Return)
            visited = set() # Track first visits
            
            # Iterate backwards through the episode to calculate returns
            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                
                # Calculate discounted return
                G = self.gamma * G + reward
                
                # First-Visit MC: Only update if this is the first time seeing (state, action) in this episode
                if (state, action) not in visited:
                    visited.add((state, action))
                    
                    # Incremental update of the Q-value average
                    self.N[state][action] += 1
                    alpha = 1.0 / self.N[state][action]
                    self.Q[state][action] += alpha * (G - self.Q[state][action])
                    
            if (ep + 1) % 1000 == 0:
                print(f"Episode {ep + 1}/{num_episodes} completed.")
        
        # After training, extract the pure greedy policy
        self._extract_policy()
        print("Monte Carlo training converged.")

    def _extract_policy(self):
        """Extracts a purely greedy, deterministic policy from the learned Q-table."""
        for r in range(self.size):
            for c in range(self.size):
                self.policy[r, c] = np.argmax(self.Q[r, c])

    def get_action(self, state):
        """Returns the optimal greedy action for testing."""
        return self.policy[tuple(state)]

    def save_policy(self, filename="policy_mc.npy"):
        np.save(filename, self.policy)
        print(f"Policy successfully saved to '{filename}'.")

    def load_policy(self, filename="policy_mc.npy"):
        self.policy = np.load(filename)
        print(f"Successfully loaded policy from '{filename}'.")