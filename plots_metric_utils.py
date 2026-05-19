import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import pandas as pd

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def nd(y_true, y_pred) -> float:
    denom = np.sum(np.abs(y_true)) + 1e-9
    return float(np.sum(np.abs(y_true - y_pred)) / denom)

def CRPS():
    pass

def compute_metrics(y_true, y_pred):

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    metrics = {}
    
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true has {len(y_true)} samples, y_pred has {len(y_pred)}")
  
    # # Remove NaN values
    # valid_idx = ~(np.isnan(y_true) | np.isnan(y_pred))
    # y_true_clean = y_true[valid_idx]
    # y_pred_clean = y_pred[valid_idx]
    
    # if len(y_true_clean) == 0:
    #     return print("[WARNING] No valid values for metric computation!")
    
    metrics['mae'] = mae(y_true, y_pred)
    metrics['rmse'] = rmse(y_true, y_pred)
    metrics['nd'] = nd(y_true, y_pred)   
   
    # if 'crps' in metric_names:
    #     residual_std = np.std(residuals)
    #     if residual_std > 0:
    #         z_scores = residuals / residual_std
    #         crps_vals = residual_std * (z_scores * (2 * norm.cdf(z_scores) - 1) + 
    #                                         2 * norm.pdf(z_scores) - 1/np.sqrt(np.pi))
    #         crps = np.mean(np.abs(crps_vals))
    #     else:
    #         crps = 0.0
    #     metrics['crps'] = crps
    
    return metrics

def plot_losses(version):
    # Load the metrics from the specific version
    metrics_df = pd.read_csv(f"/content/nf_logs/DLinear_Model/version_{version}/metrics.csv")

    epoch_metrics = metrics_df.groupby('epoch').mean()

    plt.figure(figsize=(10, 6))

    if 'train_loss_step' in epoch_metrics.columns:
        plt.plot(epoch_metrics.index, epoch_metrics['train_loss_step'],
                 label='Train Loss', color='tab:blue', alpha=0.8)

    if 'valid_loss' in epoch_metrics.columns:
        valid_data = epoch_metrics['valid_loss'].dropna()
        plt.plot(valid_data.index, valid_data,
                 label='Validation Loss', marker='o', color='tab:orange', linewidth=2)

    plt.title('Training and Validation MAE (Loss)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MAE)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()

    plt.show()
    
def plot_daily_forecast(df, title="Daily Energy Forecast: Actual vs Predicted"):

    x = df['ds']
    y_true = df['y']
    y_pred = df['DLinear']

    plt.figure(figsize=(10, 5))

    plt.plot(x, y_true, label='Actual (kWh)',
             color='blue', linewidth=2, marker='o', markersize=4)

    plt.plot(x, y_pred, label='Predicted (kWh)',
             color='orange', linewidth=2, linestyle='--', marker='x', markersize=4)

    plt.title(title, fontsize=14)
    plt.ylabel("Energy (kWh)", fontsize=12)
    plt.xlabel("Time of Day", fontsize=12)

    plt.xticks(rotation=45)

    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='upper left', fontsize=10)
    plt.tight_layout()

    plt.show()

def plot_training_validation_loss(metrics_csv_path):
    """
    Plot training and validation loss over epochs from metrics CSV file.
    
    Args:
        metrics_csv_path: Path to the metrics CSV file generated during training
    """
    metrics_df = pd.read_csv(metrics_csv_path)
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(metrics_df['epoch'], metrics_df['train_loss'],
             label='Training Loss', color='tab:blue', linewidth=2, marker='o', markersize=4)
    
    plt.plot(metrics_df['epoch'], metrics_df['val_loss'],
             label='Validation Loss', color='tab:orange', linewidth=2, marker='o', markersize=4)
    
    plt.title('Training and Validation Loss', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    
    plt.show()

def plot_validation_metrics(metrics_csv_path):
    """
    Plot validation metrics (MAE, RMSE, NRMSE, CRPS) over epochs from metrics CSV file.
    
    Args:
        metrics_csv_path: Path to the metrics CSV file generated during training
    """
    metrics_df = pd.read_csv(metrics_csv_path)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # MAE
    axes[0, 0].plot(metrics_df['epoch'], metrics_df['val_mae'],
                    color='tab:blue', linewidth=2, marker='o', markersize=4)
    axes[0, 0].set_title('Mean Absolute Error (MAE)', fontsize=12)
    axes[0, 0].set_xlabel('Epoch', fontsize=10)
    axes[0, 0].set_ylabel('MAE', fontsize=10)
    axes[0, 0].grid(True, linestyle=':', alpha=0.7)
    
    # RMSE
    axes[0, 1].plot(metrics_df['epoch'], metrics_df['val_rmse'],
                    color='tab:orange', linewidth=2, marker='o', markersize=4)
    axes[0, 1].set_title('Root Mean Squared Error (RMSE)', fontsize=12)
    axes[0, 1].set_xlabel('Epoch', fontsize=10)
    axes[0, 1].set_ylabel('RMSE', fontsize=10)
    axes[0, 1].grid(True, linestyle=':', alpha=0.7)
    
    # NRMSE
    axes[1, 0].plot(metrics_df['epoch'], metrics_df['val_nrmse'],
                    color='tab:green', linewidth=2, marker='o', markersize=4)
    axes[1, 0].set_title('Normalized RMSE (NRMSE)', fontsize=12)
    axes[1, 0].set_xlabel('Epoch', fontsize=10)
    axes[1, 0].set_ylabel('NRMSE', fontsize=10)
    axes[1, 0].grid(True, linestyle=':', alpha=0.7)
    
    # CRPS
    axes[1, 1].plot(metrics_df['epoch'], metrics_df['val_crps'],
                    color='tab:red', linewidth=2, marker='o', markersize=4)
    axes[1, 1].set_title('Continuous Ranked Probability Score (CRPS)', fontsize=12)
    axes[1, 1].set_xlabel('Epoch', fontsize=10)
    axes[1, 1].set_ylabel('CRPS', fontsize=10)
    axes[1, 1].grid(True, linestyle=':', alpha=0.7)
    
    plt.tight_layout()
    plt.show()

