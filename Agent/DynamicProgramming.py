import numpy as np

class PolicyIterationAgent:
    """
    A Dynamic Programming agent that uses Policy Iteration to solve a deterministic GridWorld.
    Alternates between Policy Evaluation and Policy Improvement.
    """
    def __init__(self, env, gamma=0.99, theta=1e-4):
        self.size = env.size
        self.gamma = gamma
        self.theta = theta
        self.goal_pos = tuple(env.goal_pos)
        
        self.V = np.zeros((self.size, self.size))
        # Start with a random policy (defaulting to 0: Up)
        self.policy = np.zeros((self.size, self.size), dtype=int)
        
        self.directions = {
            0: np.array([-1, 0]),  # Up
            1: np.array([0, 1]),   # Right
            2: np.array([1, 0]),   # Down
            3: np.array([0, -1])   # Left
        }

    def _get_transition(self, state, action):
        """Simulates the environment's dynamics."""
        state_arr = np.array(state)
        new_pos = state_arr + self.directions[action]
        new_pos = np.clip(new_pos, 0, self.size - 1)
        
        new_state = tuple(new_pos)
        is_goal = (new_state == self.goal_pos)
        
        reward = 1.0 if is_goal else -0.1
        return new_state, reward

    def _policy_evaluation(self):
        """Evaluates the current policy until the value function converges."""
        while True:
            delta = 0
            new_V = np.copy(self.V)
            
            for r in range(self.size):
                for c in range(self.size):
                    state = (r, c)
                    
                    if state == self.goal_pos:
                        continue
                    
                    # Instead of checking all actions, only check the action dictated by the CURRENT policy
                    action = self.policy[state]
                    next_state, reward = self._get_transition(state, action)
                    
                    # Update the state value based on the policy's chosen action
                    new_value = reward + self.gamma * self.V[next_state]
                    new_V[state] = new_value
                    
                    delta = max(delta, abs(new_value - self.V[state]))
            
            self.V = new_V
            if delta < self.theta:
                break

    def _policy_improvement(self):
        """Improves the policy greedily based on the current value function."""
        policy_stable = True
        
        for r in range(self.size):
            for c in range(self.size):
                state = (r, c)
                
                if state == self.goal_pos:
                    continue
                
                old_action = self.policy[state]
                
                # Look ahead to find the best possible action under the newly evaluated V(s)
                action_values = []
                for a in range(4):
                    next_state, reward = self._get_transition(state, a)
                    q_value = reward + self.gamma * self.V[next_state]
                    action_values.append(q_value)
                
                best_action = np.argmax(action_values)
                self.policy[state] = best_action
                
                # If the best action is different from the old one, the policy hasn't stabilized yet
                if old_action != best_action:
                    policy_stable = False
                    
        return policy_stable

    def solve(self):
        """Alternates evaluation and improvement until the optimal policy is found."""
        iteration = 0
        policy_stable = False
        
        while not policy_stable:
            self._policy_evaluation()
            policy_stable = self._policy_improvement()
            iteration += 1
            
        print(f"Policy Iteration converged after {iteration} iterations.")

    def get_action(self, state):
        return self.policy[tuple(state)]

    def save_policy(self, filename="policy_pi.npy"):
        np.save(filename, self.policy)
        print(f"Policy successfully saved to '{filename}'.")

    def load_policy(self, filename="policy_pi.npy"):
        self.policy = np.load(filename)
        print(f"Successfully loaded policy from '{filename}'.")

class ValueIterationAgent:
    """
    A Dynamic Programming agent that uses Value Iteration to solve a deterministic GridWorld.
    Requires a perfect model of the environment's transitions and rewards.
    """
    def __init__(self, env, gamma=0.99, theta=1e-4):
        self.size = env.size
        self.gamma = gamma # Discount factor
        self.theta = theta # Convergence threshold
        
        # Ensure goal_pos is a tuple for array indexing
        self.goal_pos = tuple(env.goal_pos)
        
        # Initialize the value function V(s) to 0 for all states
        self.V = np.zeros((self.size, self.size))
        
        # Initialize the policy: an array mapping each state to an action
        self.policy = np.zeros((self.size, self.size), dtype=int)
        
        # Define the environment's transition logic (The MDP Model)
        self.directions = {
            0: np.array([-1, 0]),  # Up
            1: np.array([0, 1]),   # Right
            2: np.array([1, 0]),   # Down
            3: np.array([0, -1])   # Left
        }

    def _get_transition(self, state, action):
        """Simulates the environment's dynamics to get the next state and reward."""
        state_arr = np.array(state)
        new_pos = state_arr + self.directions[action]
        new_pos = np.clip(new_pos, 0, self.size - 1)
        
        new_state = tuple(new_pos)
        is_goal = (new_state == self.goal_pos)
        
        # Reward function matches the environment
        reward = 1.0 if is_goal else -0.1
        return new_state, reward

    def solve(self):
        """Runs the Value Iteration algorithm to find the optimal Value Function."""
        iteration = 0
        
        while True:
            delta = 0
            new_V = np.copy(self.V)
            
            for r in range(self.size):
                for c in range(self.size):
                    state = (r, c)
                    
                    if state == self.goal_pos:
                        continue
                    
                    action_values = []
                    for a in range(4):
                        next_state, reward = self._get_transition(state, a)
                        q_value = reward + self.gamma * self.V[next_state]
                        action_values.append(q_value)
                    
                    best_value = max(action_values)
                    new_V[state] = best_value
                    delta = max(delta, abs(best_value - self.V[state]))
            
            self.V = new_V
            iteration += 1
            
            if delta < self.theta:
                print(f"Agent solved the environment in {iteration} iterations.")
                break
                
        self._extract_policy()

    def _extract_policy(self):
        """Derives the optimal policy from the converged Value Function."""
        for r in range(self.size):
            for c in range(self.size):
                state = (r, c)
                if state == self.goal_pos:
                    continue
                
                action_values = []
                for a in range(4):
                    next_state, reward = self._get_transition(state, a)
                    q_value = reward + self.gamma * self.V[next_state]
                    action_values.append(q_value)
                
                self.policy[state] = np.argmax(action_values)

    def get_action(self, state):
        """Returns the optimal action for a given state array/tuple."""
        return self.policy[tuple(state)]

    def save_policy(self, filename="policy_val.npy"):
        """Saves the computed policy to a NumPy file."""
        np.save(filename, self.policy)
        print(f"Policy successfully saved to '{filename}'.")

    def load_policy(self, filename="policy_val.npy"):
        """Loads a previously saved policy from a NumPy file."""
        self.policy = np.load(filename)
        print(f"Successfully loaded policy from '{filename}'.")