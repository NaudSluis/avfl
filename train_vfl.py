import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from vfl_deepar import SplitDataset, ClientAProjector, ClientBEncoder, ClientCEncoder, DeepARAutoregSplit, gaussian_nll_loss
from plots_metric_utils import plot_training_validation_loss, plot_validation_metrics
import matplotlib.pyplot as plt
import optuna
from optuna.trial import TrialState
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class MetricsLogger:
    """Log training and validation metrics to a CSV file."""
    
    def __init__(self, log_file):
        self.log_file = log_file
        self.fieldnames = [
            'epoch', 'train_loss', 'val_loss', 'val_mae', 'val_rmse', 'val_nrmse', 'val_crps'
        ]
        
        # Write header if file doesn't exist
        if not os.path.exists(log_file):
            with open(log_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()
    
    def log(self, metrics):
        """Append metrics dictionary to log file."""
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics)

def train_one_epoch(epoch_index, tb_writer, train_dataloader, model_opt, model, clientA_encoder, clientB_encoder, clientC_encoder, 
                    clientA_opt, clientB_opt, clientC_opt, total_epochs):
    running_loss = 0.
    last_loss = 0.

    pbar = tqdm(enumerate(train_dataloader), total=len(train_dataloader), 
                desc=f'Epoch {epoch_index + 1}/{total_epochs} [TRAIN]', leave=False)

    for i, data in pbar:

        clientA_x_context, clientB_x_context, clientC_x_context, clientA_x_future, clientB_x_future, clientC_x_future, y_context, y_future = data

        clientA_x_context = clientA_x_context.to(device)
        clientA_x_future = clientA_x_future.to(device)

        clientB_x_context = clientB_x_context.to(device)
        clientB_x_future = clientB_x_future.to(device)

        clientC_x_context = clientC_x_context.to(device)
        clientC_x_future = clientC_x_future.to(device)

        y_context = y_context.to(device)
        y_future = y_future.to(device)

        clientA_emb_context = clientA_encoder(y_context, clientA_x_context)
        clientA_emb_future = clientA_encoder(y_future, clientA_x_future)

        clientB_emb_context = clientB_encoder(clientB_x_context)
        clientB_emb_future = clientB_encoder(clientB_x_future)

        clientC_emb_context = clientC_encoder(clientC_x_context)
        clientC_emb_future = clientC_encoder(clientC_x_future)

        emb_context = torch.cat([clientA_emb_context, clientB_emb_context, clientC_emb_context], dim=-1)
        emb_future = torch.cat([clientA_emb_future, clientB_emb_future, clientC_emb_future], dim=-1)

        clientA_opt.zero_grad()
        clientB_opt.zero_grad()
        clientC_opt.zero_grad()
        model_opt.zero_grad()

        mu, sg = model(emb_context, y_context, emb_future, y_future)

        loss = gaussian_nll_loss(mu, y_future, sg)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Clip gradients to prevent explosion
        if torch.isnan(loss):
            print(f"[WARNING] NaN loss detected at epoch {epoch_index}, batch {i}")
            break

        clientA_opt.step()
        clientB_opt.step()
        clientC_opt.step()
        model_opt.step()

        running_loss += loss.item()

        last_loss = running_loss / len(train_dataloader)
    
        # Optional: Still log the final epoch loss to TensorBoard
        tb_writer.add_scalar('Loss/train_epoch_avg', last_loss, epoch_index)
        
        # Update progress bar with current loss
        pbar.set_postfix({'loss': f'{running_loss / (i + 1):.4f}'})

    return last_loss

def compute_crps(mu, sigma, y_true):
    """
    Compute CRPS (Continuous Ranked Probability Score) for Gaussian distribution.
    
    Args:
        mu: (batch, time, 1) - predicted mean
        sigma: (batch, time, 1) - predicted std
        y_true: (batch, time, 1) - actual values
    
    Returns:
        Scalar CRPS value (average across all predictions)
    """
    mu = mu.to(device)
    sigma = sigma.to(device)
    y_true = y_true.to(device)
    
    z = (y_true - mu) / (sigma + 1e-8)  # Avoid division by zero
    normal_dist = torch.distributions.Normal(
        torch.tensor(0.0, device=device), 
        torch.tensor(1.0, device=device)
    )
    
    pdf_z = torch.exp(normal_dist.log_prob(z))
    cdf_z = normal_dist.cdf(z)
    
    crps = sigma * (z * (2 * cdf_z - 1) + 2 * pdf_z - 1 / torch.sqrt(torch.tensor(torch.pi, device=device)))
    
    return crps.mean().item()

def save_checkpoint_vfl(checkpoint_path, model, clientA_encoder, clientB_encoder, clientC_encoder, model_optimizer, 
                        clientA_optimizer, clientB_optimizer, clientC_optimizer, epoch, best_loss):
    """
    Save model, encoder, optimizer, and metadata to checkpoint.
    
    Args:
        checkpoint_path: Path to save checkpoint
        model: DeepARAutoregSplit model
        clientA_encoder: ClientAProjector
        clientB_encoder: ClientBEncoder
        clientC_encoder: ClientCEncoder
        model_optimizer: Optimizer for server model
        clientA_optimizer: Optimizer for Client A encoder
        clientB_optimizer: Optimizer for Client B encoder
        clientC_optimizer: Optimizer for Client C encoder
        epoch: Current epoch number
        best_loss: Best validation loss so far
    """
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save({
        'model_state': model.state_dict(),
        'clientA_encoder_state': clientA_encoder.state_dict(),
        'clientB_encoder_state': clientB_encoder.state_dict(),
        'clientC_encoder_state': clientC_encoder.state_dict(),
        'model_optimizer_state': model_optimizer.state_dict(),
        'clientA_optimizer_state': clientA_optimizer.state_dict(),
        'clientB_optimizer_state': clientB_optimizer.state_dict(),
        'clientC_optimizer_state': clientC_optimizer.state_dict(),
        'epoch': epoch,
        'best_loss': best_loss
    }, checkpoint_path)

def load_checkpoint_vfl(checkpoint_path, model, clientA_encoder, clientB_encoder, clientC_encoder, model_optimizer,
                         clientA_optimizer, clientB_optimizer, clientC_optimizer):
    """
    Load model, encoder, and optimizer state from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: DeepARAutoregSplit model
        clientA_encoder: ClientAProjector
        clientB_encoder: ClientBEncoder
        clientC_encoder: ClientCEncoder
        model_optimizer: Optimizer for server model
        clientA_optimizer: Optimizer for Client A encoder
        clientB_optimizer: Optimizer for Client B encoder
        clientC_optimizer: Optimizer for Client C encoder

    Returns:
        Tuple of (epoch_number, best_vloss)
    """
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint {checkpoint_path} not found. Starting from scratch.")
        return 0, 1_000_000.0
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    clientA_encoder.load_state_dict(checkpoint['clientA_encoder_state'])
    clientB_encoder.load_state_dict(checkpoint['clientB_encoder_state'])
    clientC_encoder.load_state_dict(checkpoint['clientC_encoder_state'])
    model_optimizer.load_state_dict(checkpoint['model_optimizer_state'])
    clientA_optimizer.load_state_dict(checkpoint['clientA_optimizer_state'])
    clientB_optimizer.load_state_dict(checkpoint['clientB_optimizer_state'])
    clientC_optimizer.load_state_dict(checkpoint['clientC_optimizer_state'])
    resuming_epoch = checkpoint['epoch']
    best_loss = checkpoint['best_loss']
    
    print(f"Checkpoint loaded. Resuming from epoch {resuming_epoch}, best loss: {best_loss:.6f}")
    return resuming_epoch, best_loss

clientA_cols = ['electricity', 'water', 'steam', 'irrigation', 'gas', 'hotwater', 'chilledwater', 'solar', 'hour', 'day_of_week', 'month', 'days_from_start']
clientB_cols = ['airTemperature', 'cloudCoverage', 'dewTemperature', 'precipDepth1HR', 'precipDepth6HR', 'seaLvlPressure', 'windDirection', 'windSpeed']
clientC_cols = ['site_id_right', 'primaryspaceusage', 'sub_primaryspaceusage', 'sqm', 'timezone', 'industry', 'subindustry', 'heatingtype', 'yearbuilt',
                'numberoffloors', 'occupants', 'energystarscore', 'eui', 'site_eui', 'source_eui', 'leed_level', 'rating']

# ===== DATASET INITIALIZATION =====
train_dataset = SplitDataset(num_buildings=50, context=168, pred_window=168, 
                               target_col_idx=0, clientA_cols=clientA_cols, clientB_cols=clientB_cols, clientC_cols=clientC_cols, is_train=True)

val_dataset   = SplitDataset(num_buildings=50, context=168, pred_window=168, 
                               target_col_idx=0, clientA_cols=clientA_cols, clientB_cols=clientB_cols, clientC_cols=clientC_cols, is_train=False)

if len(train_dataset) == 0:
    raise ValueError("Training dataset is empty! Check data path and date filtering.")
if len(val_dataset) == 0:
    raise ValueError("Validation dataset is empty! Check data path and date filtering.")
print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")



# Model hyperparameters
context_length = 168
pred_window = 168
clientA_encoder_dim = len(clientA_cols)
clientB_encoder_dim = len(clientB_cols)
clientC_encoder_dim = len(clientC_cols)
encoder_hidden = 128
encoder_emb_dim = 32
model_hidden = 128
lstm_layers = 3
learning_rate = 1e-4
batch_size = 168
sigma_eps = 0.000001
grad_clip_norm = 1.0

# Recommended DataLoader Configuration
train_dataloader = DataLoader(
    train_dataset, 
    batch_size=1024,       
    shuffle=True,          
    num_workers=2,         
    pin_memory=True,       
    prefetch_factor=2      
)

val_dataloader = DataLoader(
    val_dataset, 
    batch_size=1024,       
    shuffle=False, 
    num_workers=2, 
    pin_memory=True
)


# Initialize model
clientA_encoder = ClientAProjector(clientA_encoder_dim, encoder_hidden, encoder_emb_dim)
clientB_encoder = ClientBEncoder(clientB_encoder_dim, encoder_hidden, encoder_emb_dim)
clientC_encoder = ClientCEncoder(clientC_encoder_dim, encoder_hidden, encoder_emb_dim)

server = DeepARAutoregSplit(encoder_emb_dim, model_hidden, pred_len=pred_window, sigma_eps=sigma_eps)

clientA = clientA_encoder.to(device)
clientB = clientB_encoder.to(device)
clientC = clientC_encoder.to(device)
server = server.to(device)

clientA_optimizer = torch.optim.Adam(clientA.parameters(), lr=learning_rate)
clientB_optimizer = torch.optim.Adam(clientB.parameters(), lr=learning_rate)
clientC_optimizer = torch.optim.Adam(clientC.parameters(), lr=learning_rate)
server_optimizer = torch.optim.Adam(server.parameters(), lr=learning_rate)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter('runs/deepar_trainer_{}'.format(timestamp))

# Initialize metrics logger
metrics_log_file = f'runs/metrics_{timestamp}.csv'
metrics_logger = MetricsLogger(metrics_log_file)

def run_many(epochs):

    # ===== HYPERPARAMETER LOGGING =====
    hparams = {
        'context_length': context_length,
        'pred_window': pred_window,
        'clientA_encoder_dim': clientA_encoder_dim,
        'clientB_encoder_dim': clientB_encoder_dim,
        'clientC_encoder_dim': clientC_encoder_dim,
        'encoder_hidden': encoder_hidden,
        'encoder_emb_dim': encoder_emb_dim,
        'model_hidden': model_hidden,
        'lstm_layers': lstm_layers,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'epochs': epochs,
        'sigma_eps': sigma_eps,
        'grad_clip_norm': grad_clip_norm,
        'optimizer': 'Adam'
    }

    print("=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    for key, value in hparams.items():
        print(f"  {key:<25} : {value}")
    print("=" * 60)

    # Create checkpoint directory
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Set resume checkpoint path if you want to continue from a previous run
    # resume_checkpoint = 'checkpoints/epoch_2.pth'  # Uncomment and modify to resume
    resume_checkpoint = None

    epoch_number = 0
    best_vloss = 1_000_000.

    # Load checkpoint if resuming
    if resume_checkpoint:
        epoch_number, best_vloss = load_checkpoint_vfl(resume_checkpoint, server, clientA_encoder, clientB_encoder, 
                                                       clientC_encoder, server_optimizer, clientA_optimizer, clientB_optimizer, clientC_optimizer)

    EPOCHS = epochs

    train_loss_history = []
    val_loss_history = []

    for epoch in range(epoch_number, EPOCHS):

        # Training 
        server.train(True)
        avg_loss = train_one_epoch(epoch, writer, train_dataloader, server_optimizer, server, clientA, clientB, clientC, clientA_optimizer,
                                   clientB_optimizer, clientC_optimizer, EPOCHS)
        train_loss_history.append(avg_loss)

        # Validation
        running_vloss = 0.0
        running_mae = 0.0
        running_rmse = 0.0
        running_nrmse = 0.0
        running_crps = 0.0

        server.eval()

        pbar_val = tqdm(enumerate(val_dataloader), total=len(val_dataloader), 
                        desc=f'Epoch {epoch + 1}/{EPOCHS} [VAL]', leave=False)

        with torch.no_grad():
            for i, vdata in pbar_val:

                vclientA_x_context, vclientB_x_context, vclientC_x_context, vclientA_x_future, vclientB_x_future, vclientC_x_future, vy_context, vy_future = vdata

                vclientA_x_context = vclientA_x_context.to(device)
                vclientA_x_future = vclientA_x_future.to(device)

                vclientB_x_context = vclientB_x_context.to(device)
                vclientB_x_future = vclientB_x_future.to(device)

                vclientC_x_context = vclientC_x_context.to(device)
                vclientC_x_future = vclientC_x_future.to(device)

                vy_context = vy_context.to(device)
                vy_future = vy_future.to(device)

                vclientA_emb_context = clientA_encoder(vy_context, vclientA_x_context)
                vclientA_emb_future = clientA_encoder(vy_future, vclientA_x_future)

                vclientB_emb_context = clientB_encoder(vclientB_x_context)
                vclientB_emb_future = clientB_encoder(vclientB_x_future)

                vclientC_emb_context = clientC_encoder(vclientC_x_context)
                vclientC_emb_future = clientC_encoder(vclientC_x_future)

                vemb_context = torch.cat([vclientA_emb_context, vclientB_emb_context, vclientC_emb_context], dim=-1)
                vemb_future = torch.cat([vclientA_emb_future, vclientB_emb_future, vclientC_emb_future], dim=-1)

                vmu, vsg = server(vemb_context, vy_context, vemb_future, y_future=None)

                # Compute metrics
                mae = torch.abs(vmu - vy_future).mean().item()
                rmse = torch.sqrt(((vmu - vy_future)**2).mean()).item()

                scale = torch.mean(torch.abs(vy_future)).item()
                nrmse = rmse / (scale + 1e-5) if scale > 1e-5 else rmse

                crps = compute_crps(vmu, vsg, vy_future)

                running_mae += mae
                running_rmse += rmse
                running_nrmse += nrmse
                running_crps += crps

                vloss = gaussian_nll_loss(vmu, vy_future, vsg)
                running_vloss += vloss.item()
            
            # pbar_val.update(1) #apperantly redundant

        num_batches = i + 1
        avg_vloss = running_vloss / num_batches
        avg_mae = running_mae / num_batches
        avg_rmse = running_rmse / num_batches
        avg_nrmse = running_nrmse / num_batches
        avg_crps = running_crps / num_batches

        val_loss_history.append(avg_vloss)

        # Log metrics to TensorBoard
        writer.add_scalars('Validation Metrics',
            {
                'MAE': avg_mae,
                'RMSE': avg_rmse,
                'NRMSE': avg_nrmse,
                'CRPS': avg_crps
            },
            epoch + 1)

        writer.add_scalars('Training vs. Validation Loss',
            {
                'Training': avg_loss,
                'Validation': avg_vloss
            },
            epoch + 1)

        writer.flush()

        # Log metrics to CSV file
        metrics_logger.log({
            'epoch': epoch + 1,
            'train_loss': f'{avg_loss:.6f}',
            'val_loss': f'{avg_vloss:.6f}',
            'val_mae': f'{avg_mae:.6f}',
            'val_rmse': f'{avg_rmse:.6f}',
            'val_nrmse': f'{avg_nrmse:.6f}',
            'val_crps': f'{avg_crps:.6f}'
        })

        print(f"Loss: {avg_loss:.4f} | Val Loss: {avg_vloss:.4f} | MAE: {avg_mae:.4f} | RMSE: {avg_rmse:.4f}")

        # Save periodic checkpoint
        periodic_checkpoint_path = os.path.join(checkpoint_dir, f'epoch_{epoch}.pth')
        save_checkpoint_vfl(periodic_checkpoint_path, server, clientA_encoder, clientB_encoder, clientC_encoder,
                         server_optimizer, clientA_optimizer, clientB_optimizer, clientC_optimizer, epoch, best_vloss)

        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            best_model_path = os.path.join(checkpoint_dir, f'best_model_{timestamp}.pth')
            save_checkpoint_vfl(best_model_path, server, clientA_encoder, clientB_encoder, clientC_encoder,
                             server_optimizer, clientA_optimizer, clientB_optimizer, clientC_optimizer, epoch, best_vloss)
            print(f"  → Best val loss: {best_vloss:.6f}")

    print("\n[SUMMARY] Training complete! Metrics saved to: " + metrics_log_file)
    writer.close()

    # Visualize training and validation metrics
    print(f"[SUMMARY] Generating plots...\n")
    plot_training_validation_loss(metrics_log_file)
    plot_validation_metrics(metrics_log_file)

