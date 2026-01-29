#!/usr/bin/env python3
"""
Random Test Case Comparison: PINN+NN2 vs Actual
==============================================
1. Loads full dataset and re-fits scalers (to match training)
2. Loads master NN2 model
3. Randomly selects 10 scenarios
4. Compares: PINN vs PINN+NN2 vs Actual Concentration
5. Reports errors
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import random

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
# DATA PROCESSING (Re-scaling logic from training)
# ═══════════════════════════════════════════════════════════════════

def prepare_data():
    print("📊 Loading and preparing data...")
    
    # Load all data
    sensors_df = pd.read_csv(CONFIG['sensor_file'])
    sensors_df['t'] = pd.to_datetime(sensors_df['t'])
    
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    meteo_df = pd.read_csv(CONFIG['meteo_file'])
    meteo_df['t'] = pd.to_datetime(meteo_df['t'])
    
    # Identify sensor columns
    all_sensor_ids = [col for col in sensors_df.columns if col.startswith('sensor_')]
    n_sensors = len(all_sensor_ids)
    
    # Align on common timestamps
    common_times = sorted(list(set(sensors_df['t']) & set(pinn_df['t']) & set(meteo_df['t'])))
    print(f"  Found {len(common_times)} common timestamps")
    
    sensors_df = sensors_df[sensors_df['t'].isin(common_times)].sort_values('t').reset_index(drop=True)
    pinn_df = pinn_df[pinn_df['t'].isin(common_times)].sort_values('t').reset_index(drop=True)
    meteo_df = meteo_df[meteo_df['t'].isin(common_times)].sort_values('t').reset_index(drop=True)
    
    # Extract raw features
    actual_sensors_raw = sensors_df[all_sensor_ids].values.astype(float)
    pinn_predictions_raw = pinn_df[all_sensor_ids].values.astype(float)
    wind_raw = meteo_df[['wind_u', 'wind_v']].values.astype(float)
    diffusion_raw = meteo_df['D'].values.astype(float).reshape(-1, 1)
    
    # Temporal features
    hour = sensors_df['t'].dt.hour
    day_of_week = sensors_df['t'].dt.dayofweek
    month = sensors_df['t'].dt.month
    is_weekend = (day_of_week >= 5).astype(float)
    temporal = np.column_stack([
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
        is_weekend,
        month / 12.0
    ])

    # Scalers
    scalers = {
        'sensors': StandardScaler(),
        'pinn': StandardScaler(),
        'wind': StandardScaler(),
        'diffusion': StandardScaler(),
    }
    
    # Fit and transform (matching colab.py logic)
    # Fit only on non-zero values
    valid_sensors = actual_sensors_raw[actual_sensors_raw != 0]
    scalers['sensors'].fit(valid_sensors.reshape(-1, 1))
    
    valid_pinn = pinn_predictions_raw[pinn_predictions_raw != 0]
    scalers['pinn'].fit(valid_pinn.reshape(-1, 1))
    
    scalers['wind'].fit(wind_raw)
    scalers['diffusion'].fit(diffusion_raw)
    
    # Transform
    actual_sensors_scaled = actual_sensors_raw.copy()
    for i in range(n_sensors):
        mask = actual_sensors_raw[:, i] != 0
        actual_sensors_scaled[mask, i] = scalers['sensors'].transform(actual_sensors_raw[mask, i].reshape(-1, 1)).flatten()
        
    pinn_predictions_scaled = pinn_predictions_raw.copy()
    for i in range(n_sensors):
        mask = pinn_predictions_raw[:, i] != 0
        pinn_predictions_scaled[mask, i] = scalers['pinn'].transform(pinn_predictions_raw[mask, i].reshape(-1, 1)).flatten()
        
    wind_scaled = scalers['wind'].transform(wind_raw)
    diffusion_scaled = scalers['diffusion'].transform(diffusion_raw)
    
    return {
        'actual': actual_sensors_raw,
        'pinn': pinn_predictions_raw,
        'actual_scaled': actual_sensors_scaled,
        'pinn_scaled': pinn_predictions_scaled,
        'wind_scaled': wind_scaled,
        'diffusion_scaled': diffusion_scaled,
        'temporal': temporal,
        'timestamps': common_times,
        'sensor_ids': all_sensor_ids,
        'scalers': scalers
    }

def run_test_cases():
    data = prepare_data()
    n_samples = len(data['timestamps'])
    
    # Load model
    print(f"🧠 Loading NN2 model from {CONFIG['model_path']}...")
    model = NN2_CorrectionNetwork(n_sensors=9).to(CONFIG['device'])
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
    model.eval()
    
    # Select 10 random indices where we have valid sensor data (at least 1 non-zero sensor)
    # AND no NaN in inputs
    all_valid_indices = []
    for i in range(n_samples):
        if not np.any(data['actual'][i] > 0): continue
        # Check for NaNs in all inputs
        inputs = [data['actual_scaled'][i], data['pinn_scaled'][i], 
                  data['wind_scaled'][i], data['diffusion_scaled'][i], data['temporal'][i]]
        if any(np.any(np.isnan(inp)) for inp in inputs): continue
        all_valid_indices.append(i)
        
    print(f"  Available valid indices for testing: {len(all_valid_indices)}")
    test_indices = random.sample(all_valid_indices, min(10, len(all_valid_indices)))
    
    print("\n" + "="*80)
    print(f"{'TIMESTAMP':<20} {'SENSOR':<12} {'ACTUAL':<8} {'PINN':<8} {'PINN+NN2':<10} {'ERROR (NN2)':<12}")
    print("="*80)
    
    results = []
    
    for idx in test_indices:
        t = data['timestamps'][idx]
        
        # Prepare inputs for NN2
        with torch.no_grad():
            curr_s = torch.FloatTensor(data['actual_scaled'][idx]).unsqueeze(0)
            pinn_p = torch.FloatTensor(data['pinn_scaled'][idx]).unsqueeze(0)
            wind = torch.FloatTensor(data['wind_scaled'][idx]).unsqueeze(0)
            diff = torch.FloatTensor(data['diffusion_scaled'][idx]).unsqueeze(0)
            temp = torch.FloatTensor(data['temporal'][idx]).unsqueeze(0)
            
            # Get corrected predictions (scaled)
            pred_scaled, _ = model(curr_s, pinn_p, wind, diff, temp)
            pred_scaled = pred_scaled.squeeze(0).numpy()
            
            # Inverse transform to ppb
            corrected_ppb = data['scalers']['sensors'].inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
            # Clip negative values
            corrected_ppb = np.maximum(corrected_ppb, 0)
            
        # Compare for each sensor that has a valid reading at this time
        for i, sid in enumerate(data['sensor_ids']):
            actual = data['actual'][idx, i]
            if actual > 0:  # Only evaluate valid measurements
                pinn = data['pinn'][idx, i]
                pinn_plus_nn2 = corrected_ppb[i]
                
                err_nn2 = abs(pinn_plus_nn2 - actual)
                err_pinn = abs(pinn - actual)
                
                print(f"{str(t):<20} {sid:<12} {actual:<8.3f} {pinn:<8.3f} {pinn_plus_nn2:<10.3f} {err_nn2:<12.3f}")
                
                results.append({
                    'timestamp': t,
                    'sensor': sid,
                    'actual': actual,
                    'pinn': pinn,
                    'pinn_nn2': pinn_plus_nn2,
                    'error_nn2': err_nn2,
                    'error_pinn': err_pinn
                })

    if not results:
        print("No results to report.")
        return

    avg_mae_nn2 = np.mean([r['error_nn2'] for r in results])
    avg_mae_pinn = np.mean([r['error_pinn'] for r in results])
    improvement = (1 - avg_mae_nn2 / avg_mae_pinn) * 100 if avg_mae_pinn > 0 else 0
    
    print("="*80)
    print(f"SUMMARY (10 Random Scenarios):")
    print(f"  Average PINN MAE:     {avg_mae_pinn:.3f} ppb")
    print(f"  Average PINN+NN2 MAE: {avg_mae_nn2:.3f} ppb")
    print(f"  Accuracy Improvement: {improvement:.1f}%")
    print("="*80)
    
    # Final confirmation against raw EDF for one sample
    print("\n🔍 Cross-verification with raw EDF data:")
    sample = results[0]
    sample_time = sample['timestamp'].strftime('%Y-%m-%dT%H:%M:%S')
    sample_sid = sample['sensor'].replace('sensor_', '') 
    
    # Check benzene_edf_2019_2021-2.csv
    try:
        edf_check = pd.read_csv('benzene_edf_2019_2021-2.csv')
        edf_check['reading_datetime'] = pd.to_datetime(edf_check['reading_datetime']).dt.strftime('%Y-%m-%dT%H:%M:%S')
        matches = edf_check[(edf_check['site_id'].astype(str) == sample_sid) & (edf_check['reading_datetime'] == sample_time)]
        
        if len(matches) > 0:
            edf_val = matches.iloc[0]['benzene_ppb']
            if pd.isna(edf_val) or edf_val == '':
                print(f"  EDF Row found but benzene_ppb is EMPTY for {sample_sid} at {sample_time}")
            else:
                print(f"  EDF Value for {sample_sid} at {sample_time}: {edf_val} ppb")
                print(f"  Our Loaded Value: {sample['actual']:.3f} ppb")
                if abs(float(edf_val) - sample['actual']) < 1e-4:
                    print("  ✅ Data integrity verified.")
                else:
                    print("  ⚠️ Value mismatch (possibly due to unit conversion or rounding).")
        else:
            print(f"  ⚠️ Could not find exact match in EDF for site_id={sample_sid} at {sample_time}")
    except Exception as e:
        print(f"  ⚠️ Error during EDF cross-verification: {e}")

if __name__ == '__main__':
    run_test_cases()
