#!/usr/bin/env python3
"""
Full Hybrid Model Accuracy Evaluation
=====================================
Calculates comprehensive accuracy metrics for PINN+NN2 on the full dataset:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Pearson Correlation (R)
- R-squared (R2)
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
from pathlib import Path
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    'sensor_file': 'sensors_final_synced.csv',
    'pinn_file': 'sensors_pinn_benzene_ppb_forecast.csv',
    'meteo_file': 'synced/BASF_Pasadena_synced_training_data.csv',
    'model_path': 'nn2_results_package-2/nn2_master_model.pth',
    'device': 'cpu',
}

# ═══════════════════════════════════════════════════════════════════
# MODEL DEFINITION
# ═══════════════════════════════════════════════════════════════════

class NN2_CorrectionNetwork(nn.Module):
    def __init__(self, n_sensors=9):
        super().__init__()
        self.n_sensors = n_sensors
        self.correction_network = nn.Sequential(
            nn.Linear(27, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_sensors)
        )
    
    def forward(self, current_sensors, pinn_predictions, wind, diffusion, temporal):
        features = torch.cat([pinn_predictions, current_sensors, wind, diffusion, temporal], dim=-1)
        corrections = self.correction_network(features)
        corrected_predictions = pinn_predictions + corrections
        return corrected_predictions, corrections

# ═══════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════

def prepare_data():
    print("📊 Loading data for full evaluation...")
    sensors_df = pd.read_csv(CONFIG['sensor_file'])
    sensors_df['t'] = pd.to_datetime(sensors_df['t'])
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    meteo_df = pd.read_csv(CONFIG['meteo_file'])
    meteo_df['t'] = pd.to_datetime(meteo_df['t'])
    
    all_sensor_ids = [col for col in sensors_df.columns if col.startswith('sensor_')]
    n_sensors = len(all_sensor_ids)
    
    common_times = sorted(list(set(sensors_df['t']) & set(pinn_df['t']) & set(meteo_df['t'])))
    sensors_df = sensors_df[sensors_df['t'].isin(common_times)].sort_values('t').reset_index(drop=True)
    pinn_df = pinn_df[pinn_df['t'].isin(common_times)].sort_values('t').reset_index(drop=True)
    meteo_df = meteo_df[meteo_df['t'].isin(common_times)].sort_values('t').reset_index(drop=True)
    
    actual_raw = sensors_df[all_sensor_ids].values.astype(float)
    pinn_raw = pinn_df[all_sensor_ids].values.astype(float)
    wind_raw = meteo_df[['wind_u', 'wind_v']].values.astype(float)
    diff_raw = meteo_df['D'].values.astype(float).reshape(-1, 1)
    
    # Temporal
    hour = sensors_df['t'].dt.hour
    day_of_week = sensors_df['t'].dt.dayofweek
    month = sensors_df['t'].dt.month
    temporal = np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day_of_week / 7), np.cos(2 * np.pi * day_of_week / 7),
        (day_of_week >= 5).astype(float), month / 12.0
    ])

    scalers = {'sensors': StandardScaler(), 'pinn': StandardScaler(), 'wind': StandardScaler(), 'diffusion': StandardScaler()}
    scalers['sensors'].fit(actual_raw[actual_raw != 0].reshape(-1, 1))
    scalers['pinn'].fit(pinn_raw[pinn_raw != 0].reshape(-1, 1))
    scalers['wind'].fit(wind_raw)
    scalers['diffusion'].fit(diff_raw)
    
    actual_scaled = actual_raw.copy()
    pinn_scaled = pinn_raw.copy()
    for i in range(n_sensors):
        m_a = (actual_raw[:, i] != 0) & (~np.isnan(actual_raw[:, i]))
        actual_scaled[m_a, i] = scalers['sensors'].transform(actual_raw[m_a, i].reshape(-1, 1)).flatten()
        m_p = (pinn_raw[:, i] != 0) & (~np.isnan(pinn_raw[:, i]))
        pinn_scaled[m_p, i] = scalers['pinn'].transform(pinn_raw[m_p, i].reshape(-1, 1)).flatten()
        
    return {
        'actual': actual_raw, 'pinn': pinn_raw, 'actual_scaled': actual_scaled, 
        'pinn_scaled': pinn_scaled, 'wind_scaled': scalers['wind'].transform(wind_raw),
        'diff_scaled': scalers['diffusion'].transform(diff_raw), 'temporal': temporal,
        'sensor_ids': all_sensor_ids, 'scalers': scalers
    }

def run_evaluation():
    data = prepare_data()
    model = NN2_CorrectionNetwork(n_sensors=9).to(CONFIG['device'])
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
    model.eval()
    
    print("🚀 Running inference on full dataset (batched)...")
    # Clean inputs
    data['actual_scaled'] = np.nan_to_num(data['actual_scaled'], nan=0.0)
    data['pinn_scaled'] = np.nan_to_num(data['pinn_scaled'], nan=0.0)
    data['wind_scaled'] = np.nan_to_num(data['wind_scaled'], nan=0.0)
    data['diff_scaled'] = np.nan_to_num(data['diff_scaled'], nan=0.0)
    data['temporal'] = np.nan_to_num(data['temporal'], nan=0.0)

    batch_size = 512
    n_samples = len(data['actual_scaled'])
    all_preds_scaled = []

    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            end = min(i + batch_size, n_samples)
            
            c_s = torch.FloatTensor(data['actual_scaled'][i:end])
            p_p = torch.FloatTensor(data['pinn_scaled'][i:end])
            w = torch.FloatTensor(data['wind_scaled'][i:end])
            d = torch.FloatTensor(data['diff_scaled'][i:end])
            t = torch.FloatTensor(data['temporal'][i:end])
            
            preds_batch, _ = model(c_s, p_p, w, d, t)
            all_preds_scaled.append(preds_batch.numpy())
            
        preds_scaled = np.vstack(all_preds_scaled)
        preds_ppb = data['scalers']['sensors'].inverse_transform(preds_scaled.reshape(-1, 1)).reshape(preds_scaled.shape)
        preds_ppb = np.maximum(preds_ppb, 0)

    # Flatten and mask
    mask = (data['actual'] > 0) & (~np.isnan(data['actual'])) & (~np.isnan(preds_ppb))
    y_true = data['actual'][mask]
    y_pinn = data['pinn'][mask]
    y_hybrid = preds_ppb[mask]
    
    # Metrics
    if len(y_true) < 2:
        print("❌ Error: Not enough valid samples for evaluation.")
        return

    mae_pinn = mean_absolute_error(y_true, y_pinn)
    mae_hybrid = mean_absolute_error(y_true, y_hybrid)
    rmse_pinn = np.sqrt(mean_squared_error(y_true, y_pinn))
    rmse_hybrid = np.sqrt(mean_squared_error(y_true, y_hybrid))
    
    # Use numpy for correlation to avoid scipy segfault
    r_hybrid = np.corrcoef(y_true, y_hybrid)[0, 1]
    r2_hybrid = r2_score(y_true, y_hybrid)
    
    print("\n" + "="*50)
    print("📈 HYBRID MODEL ACCURACY REPORT")
    print("="*50)
    print(f"{'Metric':<20} | {'PINN Baseline':<14} | {'PINN+NN2 Hybrid':<15}")
    print("-" * 50)
    print(f"{'MAE (ppb)':<20} | {mae_pinn:<14.3f} | {mae_hybrid:<15.3f}")
    print(f"{'RMSE (ppb)':<20} | {rmse_pinn:<14.3f} | {rmse_hybrid:<15.3f}")
    print(f"{'Pearson R':<20} | {'-':<14} | {r_hybrid:<15.3f}")
    print(f"{'R-squared (R2)':<20} | {'-':<14} | {r2_hybrid:<15.3f}")
    print("-" * 50)
    print(f"MAE Improvement:    | {(1 - mae_hybrid/mae_pinn)*100:.1f}%")
    print(f"RMSE Improvement:   | {(1 - rmse_hybrid/rmse_pinn)*100:.1f}%")
    print("="*50)

    # Visualization
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true, y_hybrid, alpha=0.1, color='blue', s=2)
    plt.plot([0, 10], [0, 10], 'r--', label='Perfect Agreement (1:1)')
    plt.xlabel('Actual Concentration (ppb)')
    plt.ylabel('Hybrid Prediction (ppb)')
    plt.title('Observation vs Hybrid Prediction (Full Dataset)')
    plt.xlim(0, 10)
    plt.ylim(0, 10)
    plt.legend()
    plt.grid(alpha=0.3)
    
    Path('validation/results/figures').mkdir(parents=True, exist_ok=True)
    plt.savefig('validation/results/figures/accuracy_scatter.png')
    print(f"\n✅ Plot saved to: validation/results/figures/accuracy_scatter.png")

if __name__ == '__main__':
    run_evaluation()
