import random

from torch.utils.data import DataLoader, Dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import polars as pl
import glob
import os
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import math


def gaussian_nll_loss(mu, target, sigma):

    """
    Loss function

    args:
        mu: predicted mean (batch_size x pred_len x 1)
        target: true values (batch_size x pred_len x 1)
        sigma: predicted std dev (batch_size x pred_len x 1)

    returns:
        mean negative log-likelihood loss over the batch
    """
    
    sigma = torch.clamp(sigma, min=1e-4) 
    
    variance = sigma ** 2
    loss = torch.log(sigma) + 0.5 * math.log(2 * math.pi) + 0.5 * ((target - mu) ** 2) / variance
    
    return loss.mean()

 
class DeepARAutoregSplit(nn.Module):
    # This class is the same as the one without split, different name for clarity
    def __init__(self, emb_dim: int, hidden: int = 128, 
                 pred_len: int = 24, sigma_eps: float = 1e-3):
        super(DeepARAutoregSplit, self).__init__()

        self.emb_dim = emb_dim
        self.hidden = hidden
        self.pred_len = pred_len
        self.sigma_eps = sigma_eps
    

        self.lstm_0 = nn.LSTMCell(input_size=emb_dim + 1, hidden_size=hidden) # +1 for previous target value input
        self.lstm_1 = nn.LSTMCell(input_size=hidden, hidden_size=hidden)
        self.lstm_2 = nn.LSTMCell(input_size=hidden, hidden_size=hidden)

        # Output heads for distribution parameters
        self.mu_head = nn.Linear(hidden, 1)
        self.sg_head = nn.Linear(hidden, 1)

    def _sigma(self, raw: torch.Tensor):
        """Ensure positive std dev output with a lower bound for numerical stability."""
        return F.softplus(raw) + self.sigma_eps
    
    def _init_states(self, batch_size):
        """Initialize LSTM states to zeros, ensuring they are on the same device as the model parameters."""

        device = next(self.parameters()).device
        
        states = []
        for _ in range(3):  # 3 layers
            h = torch.zeros(batch_size, self.hidden, device=device)
            c = torch.zeros(batch_size, self.hidden, device=device)
            states.append((h, c))

        return states
    
    def encode_context(self, emb_context, y_context):

        """Encode the context window to initialize LSTM states. Returns the final states after processing the context."""

        batch_size, time, emb_dim = emb_context.shape
        device = emb_context.device

        states = self._init_states(batch_size)
        
        y_prev = torch.zeros(batch_size, 1, device=device)

        for t in range(time):
            x_t = emb_context[:, t, :] #shape (batch_size x emb_dim)

            y_prev_2d = y_prev.view(batch_size, 1) # Ensure y_prev is (batch_size x 1) for concatenation

            inp = torch.cat([x_t, y_prev_2d.squeeze(-1).unsqueeze(-1)], dim=-1) #shape (batch_size x (emb_dim + 1))
            
            # Layer 0 takes 'inp', Layer 1 and 2 take the 'h' from the layer below
            states[0] = self.lstm_0(inp, states[0])
            states[1] = self.lstm_1(states[0][0], states[1]) 
            states[2] = self.lstm_2(states[1][0], states[2]) 

            y_prev = y_context[:, t] #shape (batch_size x 1) for next step teacher forcing during context encoding

        return states

    def forward(self, emb_context, y_context, emb_future, y_future):
        
        states = self.encode_context(emb_context, y_context)

        mu_out = []
        sg_out = []

        y_prev = y_context[:, -1] #shape y_ctx = batch x time

        for t in range(self.pred_len):

            current_fut_emb = emb_future[:, t, :] #shape (batch_size x emb_dim) for current future time step

            inp = torch.cat([current_fut_emb, y_prev], dim=-1)

            states[0] = self.lstm_0(inp, states[0])
            states[1] = self.lstm_1(states[0][0], states[1]) 
            states[2] = self.lstm_2(states[1][0], states[2]) 

            mu = self.mu_head(states[2][0])
            sg = self._sigma(self.sg_head(states[2][0]))

            mu_out.append(mu)
            sg_out.append(sg)

            if y_future is not None:
                y_prev = y_future[:, t]
            else:
                y_prev = torch.normal(mu, sg).detach()

        mu = torch.stack(mu_out, dim=1)
        sg = torch.stack(sg_out, dim=1)
            
        return mu, sg





# Active Client: Maps indoor features and labels to embeddings
class ClientAProjector(nn.Module):
    def __init__(self, A_dim: int, hidden: int = 64, emb_dim: int = 8):
        super().__init__()
        self.A_dim = A_dim
        in_dim = 1 + A_dim  # y_ctx + xA
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb_dim),
        )

    def forward(self, y_context: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
        # Concatenate labels and features
        y_in = y_context.unsqueeze(-1)  # (B,T,1)
        if x is None or self.A_dim == 0:
            z = y_in
        else:
            z = torch.cat([y_in, x], dim=-1)

        B, T, D = z.shape
        h = self.net(z.reshape(B * T, D)).reshape(B, T, -1)
        return h

# Passive Clients: Maps weather features & metadata to embeddings
class ClientBEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, emb_dim:int):
        super(ClientBEncoder, self).__init__()

        self.in_dim = in_dim
        self.hidden = hidden
        self.emb_dim = emb_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb_dim)
        )

    def forward(self, x):
        """x: (batch_size x seq_len x in_dim)        """
        batch_size, seq_len, dim = x.shape
        x = x.contiguous() # Ensure memory layout is correct for reshaping
        h = self.net(x.reshape(batch_size * seq_len, dim)).reshape(batch_size, seq_len, -1) # Reshape back to (batch_size x seq_len x emb_dim)

        return h
    
class ClientCEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, emb_dim:int):
        super(ClientCEncoder, self).__init__()

        self.in_dim = in_dim
        self.hidden = hidden
        self.emb_dim = emb_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb_dim)
        )

    def forward(self, x):
        """x: (batch_size x seq_len x in_dim)        """
        batch_size, seq_len, dim = x.shape
        x = x.contiguous() # Ensure memory layout is correct for reshaping
        h = self.net(x.reshape(batch_size * seq_len, dim)).reshape(batch_size, seq_len, -1) # Reshape back to (batch_size x seq_len x emb_dim)

        return h

    
class SplitDataset(Dataset):
    def __init__(self, num_buildings, context, pred_window, target_col_idx, clientA_cols, clientB_cols, clientC_cols, is_train=True, split_date='2017-06-01'):
        
        super().__init__()
        self.num_buildings = num_buildings
        self.context = context
        self.pred_window = pred_window
        self.target_col_idx = target_col_idx
        self.feature_names = None

        self.clientA_cols = clientA_cols if clientA_cols else []
        self.clientB_cols = clientB_cols if clientB_cols else []
        self.clientC_cols = clientC_cols if clientC_cols else []
        
        dataset_dir = '/content/'
        file_paths = glob.glob(os.path.join(dataset_dir, "*.parquet"))

        if len(file_paths) < num_buildings:
            print(f"[WARNING] Requested {num_buildings} buildings, but only found {len(file_paths)} files. Using all available files.")
            num_buildings = len(file_paths)
        # Random sample buildings num_buildings from file_paths
        file_paths = random.sample(file_paths, min(num_buildings, len(file_paths)))

        if len(file_paths) == 0:
            print("[WARNING] No files found! Check your directory path.")
        
        self.building_data = []
        self.valid_starts = [] 
        
        total_window = context + pred_window

        split_dt = datetime.strptime(split_date, '%Y-%m-%d')

        for i, path in enumerate(file_paths):
            
            df = pl.read_parquet(path)
            
            if df.shape[0] == 0:
                print("[WARNING] File is completely empty. Skipping.")
                continue
                
            if is_train:
                df = df.filter(pl.col('timestamp') < split_dt)
            else:
                df = df.filter(pl.col('timestamp') >= split_dt)
            
            print(f"[CHECK] Shape after timestamp filter (is_train={is_train}): {df.shape}")
            
            if df.shape[0] == 0:
                print(f"[WARNING] 0 rows left after date filtering. Skipping.")
                continue
            
            # Drop non-numeric columns for the tensor (timestamp, building, site_id, primary_use)
            numeric_df = df.select(pl.col(pl.Float32), pl.col(pl.Float64), pl.col(pl.Int8), pl.col(pl.Int16), pl.col(pl.Int32))

            if i == 0:
                self.feature_names = numeric_df.columns
                print(f"Feature names: {self.feature_names}")

            # Forward fill missing time-series data, then fill remaining with 0
            numeric_df = numeric_df.fill_nan(0.0).fill_null(strategy="forward").fill_null(0.0)

            
            data_tensor = torch.tensor(numeric_df.to_numpy(), dtype=torch.float32)
            
            # Final ensure no NaNs or infs remain, replacing them with finite values
            data_tensor = torch.nan_to_num(data_tensor, nan=0.0, posinf=1e4, neginf=-1e4)
            
            if torch.isnan(data_tensor).any():
                print(f"[WARNING] Skipping file {path} - Could not remove NaNs.")
                continue # Skip this building entirely to save the model


                
            n_rows = data_tensor.shape[0]
            
            if n_rows >= total_window:
                self.building_data.append(data_tensor)
                # Map global indices to this building
                num_samples = n_rows - total_window + 1

                #Change to sample 
                stride = 1  # 24 = Take one window per day instead of every hour
                for start_row in range(0, num_samples, stride):
                    self.valid_starts.append((len(self.building_data) - 1, start_row))

                print(f"[CHECK] Added {num_samples} valid sliding windows from this file.")
            else:
                print(f"[WARNING] Not enough rows ({n_rows}) to form a single window of size {total_window}. Skipping.")

    def __len__(self):
        return len(self.valid_starts)
    
    def __getitem__(self, idx):
        bldg_idx, start_row = self.valid_starts[idx]
        bldg_tensor = self.building_data[bldg_idx]

        clientA_columns = [self.feature_names.index(i) for i in self.feature_names if i in self.clientA_cols]
        clientB_columns = [self.feature_names.index(i) for i in self.feature_names if i in self.clientB_cols]
        clientC_columns = [self.feature_names.index(i) for i in self.feature_names if i in self.clientC_cols]

        clientA_bldg_tensor = bldg_tensor[:, clientA_columns]
        clientB_bldg_tensor = bldg_tensor[:, clientB_columns]
        clientC_bldg_tensor = bldg_tensor[:, clientC_columns]

        clientA_x_context = clientA_bldg_tensor[start_row : start_row + self.context]
        clientA_x_future = clientA_bldg_tensor[start_row + self.context : start_row + self.context + self.pred_window]

        clientB_x_context = clientB_bldg_tensor[start_row : start_row + self.context]
        clientB_x_future = clientB_bldg_tensor[start_row + self.context : start_row + self.context + self.pred_window]

        clientC_x_context = clientC_bldg_tensor[start_row : start_row + self.context]
        clientC_x_future = clientC_bldg_tensor[start_row + self.context : start_row + self.context + self.pred_window]
        
        y_context = bldg_tensor[start_row : start_row + self.context, self.target_col_idx:self.target_col_idx+1]
        y_future = bldg_tensor[start_row + self.context : start_row + self.context + self.pred_window, self.target_col_idx:self.target_col_idx+1]

        return clientA_x_context, clientB_x_context, clientC_x_context, clientA_x_future, clientB_x_future, clientC_x_future, y_context, y_future