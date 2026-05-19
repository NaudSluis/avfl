import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from central_deepar import CentralDataset, CentralEncoder, DeepARAutoreg, gaussian_nll_loss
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
            'epoch', 'train_loss', 'val_loss', 'val_mae', 'val_rmse', 'val_nd', 'val_crps'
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

def train_one_epoch(epoch_index, tb_writer, train_dataloader, optimizer, model, encoder, total_epochs):
    running_loss = 0.

    # Linearly decay Teacher Forcing from 1.0 (start) down to 0.0 (end)
    tf_ratio = max(0.0, 1.0 - (epoch_index / total_epochs))

    pbar = tqdm(enumerate(train_dataloader), total=len(train_dataloader),
                desc=f'Epoch {epoch_index + 1}/{total_epochs} [TRAIN]', leave=False)

    for i, data in pbar:

        x_context, x_future, y_context, y_future = data
        x_context = x_context.to(device)
        x_future = x_future.to(device)
        y_context = y_context.to(device)
        y_future = y_future.to(device)

        emb_context = encoder(x_context)
        emb_future = encoder(x_future)

        optimizer.zero_grad()

        mu, sg = model(emb_context, y_context, emb_future, y_future, tf_ratio)

        loss = gaussian_nll_loss(mu, y_future, sg)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Clip gradients to prevent explosion
        if torch.isnan(loss):
            print(f"[WARNING] NaN loss detected at epoch {epoch_index}, batch {i}")
            break

        optimizer.step()

        running_loss += loss.item()

        # Log every 1000 batches
        if i % 1000 == 999:
            tb_x = epoch_index * len(train_dataloader) + i + 1
            tb_writer.add_scalar('Loss/train', running_loss / 1000, tb_x)
            running_loss = 0.

        # Update progress bar with current loss
        pbar.set_postfix({'loss': f'{running_loss / (i + 1):.4f}'})

    avg_loss = running_loss / (i + 1) if (i + 1) > 0 else 0.0 # Calculate average loss for the epoch
    return avg_loss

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

def save_checkpoint(checkpoint_path, model, encoder, optimizer, epoch, best_loss):
    """
    Save model, encoder, optimizer, and metadata to checkpoint.

    Args:
        checkpoint_path: Path to save checkpoint
        model: DeepARAutoreg model
        encoder: CentralEncoder
        optimizer: Optimizer
        epoch: Current epoch number
        best_loss: Best validation loss so far
    """
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save({
        'model_state': model.state_dict(),
        'encoder_state': encoder.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'best_loss': best_loss
    }, checkpoint_path)

def load_checkpoint(checkpoint_path, model, encoder, optimizer):
    """
    Load model, encoder, and optimizer state from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: DeepARAutoreg model
        encoder: CentralEncoder
        optimizer: Optimizer

    Returns:
        Tuple of (epoch_number, best_vloss)
    """
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint {checkpoint_path} not found. Starting from scratch.")
        return 0, 1_000_000.0

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    encoder.load_state_dict(checkpoint['encoder_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    resuming_epoch = checkpoint['epoch']
    best_loss = checkpoint['best_loss']

    print(f"Checkpoint loaded. Resuming from epoch {resuming_epoch}, best loss: {best_loss:.6f}")
    return resuming_epoch, best_loss


# ===== DATASET INITIALIZATION =====
train_dataset = CentralDataset(num_buildings=50, context=168, pred_window=24,
                               target_col_idx=0, is_train=True)

val_dataset   = CentralDataset(num_buildings=50, context=168, pred_window=24,
                               target_col_idx=0, is_train=False)

if len(train_dataset) == 0:
    raise ValueError("Training dataset is empty! Check data path and date filtering.")
if len(val_dataset) == 0:
    raise ValueError("Validation dataset is empty! Check data path and date filtering.")
print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")


# Model hyperparameters
context_length = 168
pred_window = 24
encoder_input_dim = 45 # Change to dynamic calculation based on dataset features
encoder_hidden = 128
encoder_emb_dim = 32
model_hidden = 128
lstm_layers = 3
learning_rate = 1e-4
batch_size = 1024
sigma_eps = 0.1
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
    shuffle=False, # Set shuffle to False for consistent plotting
    num_workers=2,
    pin_memory=True
)

# Initialize model
encoder = CentralEncoder(encoder_input_dim, encoder_hidden, encoder_emb_dim)
model = DeepARAutoreg(encoder_emb_dim, model_hidden, pred_len=pred_window, sigma_eps=sigma_eps)

encoder = encoder.to(device)
model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
writer = SummaryWriter('runs/deepar_trainer_{}'.format(timestamp))

# Initialize metrics logger
metrics_log_file = f'runs/metrics_{timestamp}.csv'
metrics_logger = MetricsLogger(metrics_log_file)

def run_many(epochs):

    # Early stopping parameters
    patience = 5
    min_delta = 0.001 # Minimum change to be considered an improvement

    # ===== HYPERPARAMETER LOGGING =====
    hparams = {
        'context_length': context_length,
        'pred_window': pred_window,
        'encoder_input_dim': encoder_input_dim,
        'encoder_hidden': encoder_hidden,
        'encoder_emb_dim': encoder_emb_dim,
        'model_hidden': model_hidden,
        'lstm_layers': lstm_layers,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'epochs': epochs,
        'sigma_eps': sigma_eps,
        'grad_clip_norm': grad_clip_norm,
        'optimizer': 'Adam',
        'early_stopping_patience': patience,
        'early_stopping_min_delta': min_delta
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
    epochs_no_improve = 0

    # Load checkpoint if resuming
    if resume_checkpoint:
        epoch_number, best_vloss = load_checkpoint(resume_checkpoint, model, encoder, optimizer)

    EPOCHS = epochs

    train_loss_history = []
    val_loss_history = []

    for epoch in range(epoch_number, EPOCHS):

        # Training
        model.train(True)
        avg_loss = train_one_epoch(epoch, writer, train_dataloader, optimizer, model, encoder, EPOCHS)
        train_loss_history.append(avg_loss)

        # Validation
        running_vloss = 0.0
        running_mae = 0.0
        running_rmse = 0.0
        running_crps = 0.0

        model.eval()

        pbar_val = tqdm(enumerate(val_dataloader), total=len(val_dataloader),
                        desc=f'Epoch {epoch + 1}/{EPOCHS} [VAL]', leave=False)

        with torch.no_grad():
            for i, vdata in pbar_val:
                vx_context, vx_future, vy_context, vy_future = vdata
                vx_context = vx_context.to(device)
                vx_future = vx_future.to(device)
                vy_context = vy_context.to(device)
                vy_future = vy_future.to(device)

                vemb_context = encoder(vx_context)
                vemb_future = encoder(vx_future)

                vmu, vsg = model(vemb_context, vy_context, vemb_future, y_future=None)

                mae = torch.abs(vmu - vy_future).mean().item()
                rmse = torch.sqrt(((vmu - vy_future)**2).mean()).item()


                crps = compute_crps(vmu, vsg, vy_future)

                running_mae += mae
                running_rmse += rmse
                running_crps += crps

                vloss = gaussian_nll_loss(vmu, vy_future, vsg)
                running_vloss += vloss.item()

            pbar_val.update(1)

        num_batches = i + 1
        avg_vloss = running_vloss / num_batches
        avg_mae = running_mae / num_batches
        avg_rmse = running_rmse / num_batches
        avg_crps = running_crps / num_batches

        val_loss_history.append(avg_vloss)

        # Log metrics to TensorBoard
        writer.add_scalars('Validation Metrics',
            {
                'MAE': avg_mae,
                'RMSE': avg_rmse,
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
            'val_crps': f'{avg_crps:.6f}'
        })

        print(f"Loss: {avg_loss:.4f} | Val Loss: {avg_vloss:.4f} | MAE: {avg_mae:.4f} | RMSE: {avg_rmse:.4f} | CRPS: {avg_crps:.4f}")

        # Save periodic checkpoint
        periodic_checkpoint_path = os.path.join(checkpoint_dir, f'epoch_{epoch}.pth')
        save_checkpoint(periodic_checkpoint_path, model, encoder, optimizer, epoch, best_vloss)

        # Early stopping logic
        if avg_vloss < best_vloss - min_delta:
            best_vloss = avg_vloss
            epochs_no_improve = 0
            best_model_path = os.path.join(checkpoint_dir, f'best_model_{timestamp}.pth')
            save_checkpoint(best_model_path, model, encoder, optimizer, epoch, best_vloss)
            print(f"  → Best val loss: {best_vloss:.6f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                print(f"Early stopping triggered after {patience} epochs without improvement.")
                break # Exit the training loop

    print("\n[SUMMARY] Training complete! Metrics saved to: " + metrics_log_file)
    writer.close()

    # Visualize training and validation metrics
    print(f"\n[SUMMARY] Generating plots\n")
    plot_training_validation_loss(metrics_log_file)
    plot_validation_metrics(metrics_log_file)


def hyperparameter_tune(train_dl, val_dl, n_trials=20, n_epochs=3):
    """
    Hyperparameter tuning using Optuna for DeepAR model.
    
    Args:
        train_dl: Training dataloader
        val_dl: Validation dataloader
        n_trials: Number of Optuna trials (default 20)
        n_epochs: Number of epochs per trial (default 3)
    
    Returns:
        Dictionary with best hyperparameters
    """
    
    def objective(trial):
        """Objective function for Optuna optimization."""
        
        # Suggest hyperparameters
        encoder_hidden = trial.suggest_int('encoder_hidden', 64, 256, step=32)
        encoder_emb_dim = trial.suggest_int('encoder_emb_dim', 16, 512, step=8)
        model_hidden = trial.suggest_int('model_hidden', 32, 256, step=32)
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        sigma_eps = trial.suggest_float('sigma_eps', 1e-8, 1e-5, log=True)
        grad_clip = trial.suggest_float('grad_clip', 0.5, 5.0)
        
        # Create fresh encoder and model for this trial
        trial_encoder = CentralEncoder(45, encoder_hidden, encoder_emb_dim)
        trial_encoder = trial_encoder.to(device)
        
        trial_model = DeepARAutoreg(
            trial_encoder, 
            encoder_emb_dim, 
            model_hidden, 
            pred_len=168, 
            sigma_eps=sigma_eps
        )
        trial_model = trial_model.to(device)
        
        optimizer = torch.optim.Adam(trial_model.parameters(), lr=learning_rate)
        
        # Train for limited epochs
        best_val_loss = float('inf')
        
        for epoch in range(n_epochs):
            # Training phase
            trial_model.train(True)
            running_loss = 0.0
            
            for i, data in enumerate(train_dl):
                x_context, x_future, y_context, y_future = data
                x_context = x_context.to(device)
                x_future = x_future.to(device)
                y_context = y_context.to(device)
                y_future = y_future.to(device)
                
                emb_context = trial_encoder(x_context)
                emb_future = trial_encoder(x_future)
                
                optimizer.zero_grad()
                mu, sg = trial_model(emb_context, y_context, emb_future, y_future)
                loss = gaussian_nll_loss(mu, y_future, sg)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(trial_model.parameters(), max_norm=grad_clip)
                optimizer.step()
                running_loss += loss.item()
            
            # Validation phase
            trial_model.eval()
            running_vloss = 0.0
            
            with torch.no_grad():
                for i, vdata in enumerate(val_dl):
                    vx_context, vx_future, vy_context, vy_future = vdata
                    vx_context = vx_context.to(device)
                    vx_future = vx_future.to(device)
                    vy_context = vy_context.to(device)
                    vy_future = vy_future.to(device)
                    
                    vemb_context = trial_encoder(vx_context)
                    vemb_future = trial_encoder(vx_future)
                    
                    vmu, vsg = trial_model(vemb_context, vy_context, vemb_future, y_future=None)
                    vloss = gaussian_nll_loss(vmu, vy_future, vsg)
                    running_vloss += vloss.item()
            
            avg_vloss = running_vloss / (i + 1)
            best_val_loss = min(best_val_loss, avg_vloss)
            
            # Report intermediate value for pruning
            trial.report(avg_vloss, epoch)
            
            # Prune if not promising
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        return best_val_loss
    
    # Create study and optimize
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner()
    )
    
    print(f"\n{'='*60}")
    print(f"HYPERPARAMETER TUNING WITH OPTUNA")
    print(f"Trials: {n_trials} | Epochs per trial: {n_epochs}")
    print(f"{'='*60}")
    
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # Get best trial
    best_trial = study.best_trial
    
    print(f"\n{'='*60}")
    print(f"TUNING COMPLETE")
    print(f"Best validation loss: {best_trial.value:.6f}")
    print(f"\nBest hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"  {key:<20}: {value}")
    print(f"{'='*60}\n")
    
    return best_trial.params