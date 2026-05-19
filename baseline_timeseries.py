import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import polars as pl
from datetime import datetime
from neuralforecast import NeuralForecast
from neuralforecast.models import DLinear
from pytorch_lightning.loggers import CSVLogger
import warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy.stats import norm
import random
from plots_metric_utils import compute_metrics, plot_losses, plot_daily_forecast

def load_data_dlinear(num_buildings=50, dataset_dir=None, is_train=True, split_date='2017-06-01',
                      target_col='electricity', include_static_features=True):

    if dataset_dir is None:
        dataset_dir = '/content/'

    file_paths = sorted(glob.glob(os.path.join(dataset_dir, "*.parquet")))

    if len(file_paths) < num_buildings:
        print(f"[WARNING] Requested {num_buildings} buildings, but only found {len(file_paths)} files. Using all available files.")
        num_buildings = len(file_paths)
        
    # Random sample buildings num_buildings from file_paths
    file_paths = random.sample(file_paths, min(num_buildings, len(file_paths)))

    if len(file_paths) == 0:
        print(f"[WARNING] No parquet files found in {dataset_dir}")
        return None

    split_dt = datetime.strptime(split_date, '%Y-%m-%d')
    all_dfs = []

    static_categorical = [
        'primaryspaceusage', 'sub_primaryspaceusage', 'timezone',
        'industry', 'subindustry', 'heatingtype', 'leed_level', 'rating'
    ]
    static_numeric = [
        'sqm', 'yearbuilt', 'numberoffloors', 'occupants',
        'energystarscore', 'eui', 'site_eui', 'source_eui'
    ]

    dynamic_features = [
        'water', 'steam', 'irrigation', 'gas', 'hotwater', 'chilledwater', 'solar',
        'airTemperature', 'cloudCoverage', 'dewTemperature', 'precipDepth1HR',
        'precipDepth6HR', 'seaLvlPressure', 'windDirection', 'windSpeed',
        'hour', 'day_of_week', 'month', 'days_from_start'
    ]

    for file_idx, path in enumerate(file_paths):

        df_pl = pl.read_parquet(path)

        if df_pl.shape[0] == 0:
            print(f"[WARNING] File is empty. Skipping.")
            continue

        df = df_pl.to_pandas()

        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        else:
            print(f"[WARNING] No 'timestamp' column found. Skipping file.")
            continue

        if is_train:
            df = df[df['timestamp'] < split_dt].copy()
        else:
            df = df[df['timestamp'] >= split_dt].copy()

        if df.shape[0] == 0:
            print(f"[WARNING] 0 rows after date filtering. Skipping.")
            continue

        if 'building' in df.columns:
            df['unique_id'] = df['building'].astype(str)
            df = df.drop(columns=['building'])
        else:
            filename = os.path.basename(path).replace('.parquet', '')
            df['unique_id'] = filename

        df = df.rename(columns={'timestamp': 'ds'})

        if target_col not in df.columns:
            print(f"[WARNING] Target column '{target_col}' not found. Skipping file.")
            continue

        numeric_cols = df.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).columns
        df[numeric_cols] = df[numeric_cols].ffill().fillna(0.0)

        keep_cols = ['unique_id', 'ds', target_col]

        for col in dynamic_features:
            if col in df.columns and col != target_col:
                keep_cols.append(col)

        if include_static_features:
            for col in static_categorical + static_numeric:
                if col in df.columns:
                    keep_cols.append(col)

        available_cols = [col for col in keep_cols if col in df.columns]
        df = df[available_cols].sort_values('ds').reset_index(drop=True)

        n_other_features = len(available_cols) - 3  # Exclude unique_id, ds, and target
        print(f"[CHECK] Shape: {df.shape}, Columns: {len(available_cols)} (1 id + 1 timestamp + 1 target + {n_other_features} features)")
        all_dfs.append(df)

    if not all_dfs:
        print("[ERROR] No data was loaded!")
        return None

    combined_df = pd.concat(all_dfs, ignore_index=True)

    combined_df = combined_df.sort_values(['unique_id', 'ds']).reset_index(drop=True)

    numeric_cols = combined_df.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).columns
    for col in numeric_cols:
        combined_df[col] = combined_df[col].replace([float('inf'), float('-inf')], 0.0)

    print(f"\n[SUMMARY] Combined shape: {combined_df.shape}")
    print(f"[SUMMARY] Unique buildings: {combined_df['unique_id'].nunique()}")
    print(f"[SUMMARY] Target column: {target_col}")
    print(f"[SUMMARY] Date range: {combined_df['ds'].min()} to {combined_df['ds'].max()}")

    # Print feature summary
    feature_cols = [col for col in combined_df.columns if col not in ['unique_id', 'ds', target_col]]
    dynamic_in_data = [col for col in feature_cols if col in dynamic_features]
    static_in_data = [col for col in feature_cols if col in static_categorical + static_numeric]
    print(f"[SUMMARY] Total Columns: {len(combined_df.columns)}")
    print(f"[SUMMARY]   - unique_id: 1")
    print(f"[SUMMARY]   - ds (timestamp): 1")
    print(f"[SUMMARY]   - target ({target_col}): 1")
    print(f"[SUMMARY]   - dynamic features: {len(dynamic_in_data)}")
    if include_static_features:
        print(f"[SUMMARY]   - static features: {len(static_in_data)}")

    return combined_df

split_date = '2017-06-01'

df_train = load_data_dlinear(
    num_buildings=50,
    is_train=True,
    split_date=split_date,
    target_col='electricity',
    include_static_features=True
)

df_test = load_data_dlinear(
    num_buildings=50,
    is_train=False,
    split_date=split_date,
    target_col='electricity',
    include_static_features=True
)

if df_train is None or df_test is None:
    print("Data load failed.")
elif len(df_test) == 0:
    print("Test set empty.")
else:
    # ===== COMPUTE SCALING PARAMETERS FROM TRAINING DATA =====
    electricity_mean = df_train['electricity'].mean()
    electricity_std = df_train['electricity'].std()
    
    print(f"\n[SCALING] Electricity mean: {electricity_mean:.6f}, std: {electricity_std:.6f}")
    
    # Scale the electricity column
    df_train['electricity'] = (df_train['electricity'] - electricity_mean) / electricity_std
    df_test['electricity'] = (df_test['electricity'] - electricity_mean) / electricity_std
    
    print(f"[SCALING] Scaled electricity to unit variance")
    
    logger = CSVLogger("nf_logs", name="DLinear_Model")

    model = DLinear(
        h=24,
        input_size=168,
        max_steps=1000,
        early_stop_patience_steps=5,
        logger=logger
    )
    nf = NeuralForecast(
        models=[model],
        freq='h'
    )

    df_train_nf = df_train.copy().rename(columns={'electricity': 'y'})
    nf.fit(df_train_nf, val_size=24)

    print(f"\n[Predictions] Generating forecasts for the first 24h of the test set...")
    Y_hat_df = nf.predict()

    # ===== UNSCALE PREDICTIONS =====
    Y_hat_df['DLinear'] = Y_hat_df['DLinear'] * electricity_std + electricity_mean
    
    Y_test_truth = df_test[['unique_id', 'ds', 'electricity']].copy()
    Y_test_truth = Y_test_truth.rename(columns={'electricity': 'y'})
    
    # Unscale test truth values
    Y_test_truth['y'] = Y_test_truth['y'] * electricity_std + electricity_mean

    merged_df = Y_hat_df.merge(Y_test_truth, on=['unique_id', 'ds'])

    print("\n[METRICS] Computing metrics on unscaled values...")
    compute_metrics(merged_df)

plot_losses(1)
plot_daily_forecast(merged_df[-23:-1])