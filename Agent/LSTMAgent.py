import numpy as np
import torch as T
import torch.nn.functional as F

from collections import deque
from Lib.Noise import OUActionNoise
from Lib.ReplayBuffer import RecurrentReplayBuffer
from Networks.LSTMNetworks import LSTMActor, LSTMCritic


class LSTM_DDPG_Agent(object):
    def __init__(
        self,
        alpha,
        beta,
        input_dims,
        tau,
        env,
        seq_len=5,
        gamma=0.99,
        n_actions=2,
        max_mem=1000000,
        hidden_size=256,
        batch_size=64,
        chkpt_dir="./tmp/lstm",
    ):

        self.gamma = gamma
        self.tau = tau
        self.seq_len = seq_len
        self.input_dims = input_dims[0]
        self.n_actions = n_actions
        self.batch_size = batch_size

        # Use Recurrent Buffer
        self.memory = RecurrentReplayBuffer(max_mem, input_dims, n_actions, seq_len)

        # Observation History (For inference)
        self.obs_history = deque(maxlen=seq_len)

        self.actor = LSTMActor(
            alpha,
            self.input_dims,
            hidden_size,
            n_actions,
            seq_len,
            "Actor",
            chkpt_dir,
            device="cpu",  # set "best" if you want the machine to choose
        )
        self.critic = LSTMCritic(
            beta,
            self.input_dims,
            hidden_size,
            n_actions,
            seq_len,
            "Critic",
            chkpt_dir,
            device="cpu",  # set "best" if you want the machine to choose
        )

        self.target_actor = LSTMActor(
            alpha,
            self.input_dims,
            hidden_size,
            n_actions,
            seq_len,
            "TargetActor",
            chkpt_dir,
            device="cpu",  # set "best" if you want the machine to choose
        )
        self.target_critic = LSTMCritic(
            beta,
            self.input_dims,
            hidden_size,
            n_actions,
            seq_len,
            "TargetCritic",
            chkpt_dir,
            device="cpu",  # set "best" if you want the machine to choose
        )

        self.noise = OUActionNoise(mu=np.zeros(n_actions))
        self.update_network_parameters(tau=1)

    def reset_history(self, initial_obs):
        """Must be called at the start of every episode!"""
        self.obs_history.clear()
        # Fill history with copies of the initial state
        for _ in range(self.seq_len):
            self.obs_history.append(initial_obs)

    def choose_action(self, observation, evaluate=False):
        self.obs_history.append(observation)

        # Convert deque to array
        full_history = np.array(self.obs_history, dtype=np.float32)  # [seq_len, obs]

        state_seq = np.array([full_history], dtype=np.float32)
        state_seq = T.tensor(state_seq).to(self.actor.device)

        self.actor.eval()
        mu = self.actor.forward(state_seq).to(self.actor.device)

        if not evaluate:
            noise = T.tensor(self.noise(), dtype=T.float).to(self.actor.device)
            mu_prime = mu + noise
        else:
            mu_prime = mu

        self.actor.train()
        return mu_prime.cpu().detach().numpy()[0]

    def remember(self, state, action, reward, new_state, done):
        # We store single transitions.
        # The Buffer logic handles stitching them into sequences for training.
        self.memory.store_transition(state, action, reward, new_state, done)

    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return

        try:
            state, action, reward, new_state, done = self.memory.sample_buffer(
                self.batch_size
            )
        except ValueError:
            return  # Not enough history yet

        # Tensors
        # States are now [Batch, Seq_Len, Obs]
        state = T.tensor(state, dtype=T.float).to(self.actor.device)
        new_state = T.tensor(new_state, dtype=T.float).to(self.actor.device)
        action = T.tensor(action, dtype=T.float).to(self.actor.device)
        reward = T.tensor(reward, dtype=T.float).to(self.actor.device)
        done = T.tensor(done, dtype=T.int8).to(self.actor.device)

        self.target_actor.eval()
        self.target_critic.eval()
        self.actor.eval()
        self.critic.eval()

        # Target Update
        with T.no_grad():
            target_actions = self.target_actor.forward(new_state)
            critic_value_ = self.target_critic.forward(new_state, target_actions)

            target = []
            for j in range(self.batch_size):
                target.append(reward[j] + self.gamma * critic_value_[j] * (1 - done[j]))
            target = T.tensor(target, dtype=T.float).to(self.actor.device)
            target = target.view(self.batch_size, 1)

        # Critic Update
        self.critic.train()
        critic_value = self.critic.forward(state, action)
        self.critic.optimizer.zero_grad()
        critic_loss = F.mse_loss(target, critic_value)
        critic_loss.backward()
        self.critic.optimizer.step()

        # Actor Update
        self.actor.train()
        self.actor.optimizer.zero_grad()
        mu = self.actor.forward(state)
        actor_loss = -self.critic.forward(state, mu)
        actor_loss = T.mean(actor_loss)
        actor_loss.backward()
        self.actor.optimizer.step()

        self.update_network_parameters()

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        actor_params = self.actor.named_parameters()
        target_actor_params = self.target_actor.named_parameters()
        target_actor_dict = dict(target_actor_params)
        for name, param in actor_params:
            target_actor_dict[name].data.copy_(
                tau * param.data + (1 - tau) * target_actor_dict[name].data
            )

        critic_params = self.critic.named_parameters()
        target_critic_params = self.target_critic.named_parameters()
        target_critic_dict = dict(target_critic_params)
        for name, param in critic_params:
            target_critic_dict[name].data.copy_(
                tau * param.data + (1 - tau) * target_critic_dict[name].data
            )

    def save_models(self):
        self.actor.save_checkpoint()
        self.target_actor.save_checkpoint()
        self.critic.save_checkpoint()
        self.target_critic.save_checkpoint()

    def load_models(self):
        self.actor.load_checkpoint()
        self.target_actor.load_checkpoint()
        self.critic.load_checkpoint()
        self.target_critic.load_checkpoint()
