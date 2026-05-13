import torch as T
import torch.nn as nn
import torch.nn.functional as F

class LSTMActor(nn.Module):
    def __init__(self, alpha, input_dims, hidden_size, n_actions, seq_len, name, chkpt_dir, device="cpu"):
        super(LSTMActor, self).__init__()
        self.checkpoint_file = f"{chkpt_dir}/{name}_lstm_ddpg"
        self.seq_len = seq_len
        
        # LSTM Layer
        # Input: (Batch, Seq, Features)
        self.lstm = nn.LSTM(input_size=input_dims, hidden_size=hidden_size, 
                            batch_first=True)
        
        # FC Layers (Process the last hidden state)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, n_actions)
        
        self.optimizer = T.optim.Adam(self.parameters(), lr=alpha)
        if device == "cuda:0":
            self.device = T.device("cuda:0")
        elif device == "cpu":
            self.device = T.device("cpu")
        else:
            self.device = T.device("cuda:0" if T.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state_seq):
        # state_seq: [Batch, Seq_Len, Obs_Dim]
        
        # LSTM output: output, (h_n, c_n)
        # We only care about the feature vector of the last timestep
        lstm_out, (h_n, _) = self.lstm(state_seq)
        
        # h_n shape: [layers, batch, hidden] -> Take last layer
        features = h_n[-1] 
        
        x = F.relu(self.fc1(features))
        x = T.tanh(self.fc2(x)) # Action [-1, 1]
        
        return x
        
    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file, map_location=self.device))

class LSTMCritic(nn.Module):
    def __init__(self, beta, input_dims, hidden_size, n_actions, seq_len, name, chkpt_dir, device="cpu"):
        super(LSTMCritic, self).__init__()
        self.checkpoint_file = f"{chkpt_dir}/{name}_lstm_ddpg"
        
        # State processing
        self.lstm = nn.LSTM(input_size=input_dims, hidden_size=hidden_size, 
                            batch_first=True)
        
        # Action is concatenated with LSTM output
        self.fc1 = nn.Linear(hidden_size + n_actions, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1) # Q-Value
        
        self.optimizer = T.optim.Adam(self.parameters(), lr=beta)
        if device == "cuda:0":
            self.device = T.device("cuda:0")
        elif device == "cpu":
            self.device = T.device("cpu")
        else:
            self.device = T.device("cuda:0" if T.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state_seq, action):
        # state_seq: [Batch, Seq, Obs]
        # action:    [Batch, Actions]
        
        lstm_out, (h_n, _) = self.lstm(state_seq)
        state_features = h_n[-1] # [Batch, Hidden]
        
        # Concatenate State Features + Action
        cat = T.cat([state_features, action], dim=1)
        
        x = F.relu(self.fc1(cat))
        q_value = self.fc2(x)
        
        return q_value

    def save_checkpoint(self):
        T.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        self.load_state_dict(T.load(self.checkpoint_file, map_location=self.device))