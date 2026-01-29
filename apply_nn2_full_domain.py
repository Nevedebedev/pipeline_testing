#!/usr/bin/env python3
"""
Apply NN2 Corrections to Full Spatial Domain via Interpolation (3-Hour Forecast)

This script:
1. Loads trained NN2 model
2. Generates 9 corrections at sensor locations for each timestamp
3. Spatially interpolates corrections across entire domain
4. Applies corrections to PINN baseline anywhere
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from scipy.interpolate import griddata, Rbf
from pathlib import Path
import json
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    'model_path': 'nn2_results_package/nn2_master_model_forecast.pth',  # Retrained NN2
    'pinn_predictions': 'sensors_pinn_benzene_ppb_forecast.csv',  # Wide format!
    'sensor_data': 'sensors_final_synced.csv',
    'meteo_data': 'synced/BASF_Pasadena_synced_training_data.csv',
    'output_dir': 'nn2_corrected_domain_forecast/',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    
    # Lead time in seconds
    'lead_time_sec': 10800,
    
    # Spatial domain
    'x_min': 0,
    'x_max': 30000,  # 30 km
    'y_min': 0,
    'y_max': 30000,
    'resolution': 100,  # meters (100m grid)
    
    # Interpolation method: 'cubic', 'linear', 'rbf'
    'interpolation_method': 'cubic',
}

# Sensor locations (from sensors_final_synced.csv)
SENSOR_LOCATIONS = {
    '482010026': (13972.62, 19915.57),
    '482010057': (3017.18, 12334.2),
    '482010069': (817.42, 9218.92),
    '482010617': (27049.57, 22045.66),
    '482010803': (8836.35, 15717.2),
    '482011015': (18413.8, 15068.96),
    '482011035': (1159.98, 12272.52),
    '482011039': (13661.93, 5193.24),
    '482016000': (1546.9, 6786.33),
}

# ═══════════════════════════════════════════════════════════════════
# NN2 MODEL DEFINITION (must match training)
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
# SPATIAL INTERPOLATION
# ═══════════════════════════════════════════════════════════════════

def interpolate_corrections(sensor_coords, corrections, grid_x, grid_y, method='cubic'):
    """
    Interpolate 9 correction values to full spatial grid
    
    Args:
        sensor_coords: List of (x, y) tuples for 9 sensors
        corrections: Array of 9 correction values
        grid_x, grid_y: 2D meshgrid of coordinates
        method: 'cubic', 'linear', or 'rbf'
    
    Returns:
        2D array of interpolated corrections
    """
    sensor_x = np.array([coord[0] for coord in sensor_coords])
    sensor_y = np.array([coord[1] for coord in sensor_coords])
    
    if method == 'rbf':
        # Radial Basis Function interpolation (smoother, better for sparse data)
        rbf = Rbf(sensor_x, sensor_y, corrections, function='multiquadric', smooth=0.1)
        correction_field = rbf(grid_x, grid_y)
    else:
        # Scipy griddata (cubic or linear)
        points = np.column_stack([sensor_x, sensor_y])
        correction_field = griddata(
            points, 
            corrections, 
            (grid_x, grid_y), 
            method=method,
            fill_value=0.0  # Outside convex hull of sensors
        )
    
    return correction_field


# ═══════════════════════════════════════════════════════════════════
# MAIN PROCESSING
# ═══════════════════════════════════════════════════════════════════

def load_model(model_path, device):
    """Load trained NN2 model"""
    model = NN2_CorrectionNetwork(n_sensors=9).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"✓ Loaded NN2 model from {model_path}")
    return model


def create_spatial_grid(config):
    """Create meshgrid for full domain"""
    x = np.arange(config['x_min'], config['x_max'], config['resolution'])
    y = np.arange(config['y_min'], config['y_max'], config['resolution'])
    grid_x, grid_y = np.meshgrid(x, y)
    
    print(f"✓ Created spatial grid: {grid_x.shape[0]} x {grid_x.shape[1]} points")
    print(f"  Resolution: {config['resolution']}m")
    print(f"  Domain: [{config['x_min']}, {config['x_max']}] x [{config['y_min']}, {config['y_max']}]")
    
    return grid_x, grid_y


def process_full_domain():
    """Main processing pipeline"""
    
    print("\n" + "="*70)
    print("🌍 NN2 FULL-DOMAIN CORRECTION VIA SPATIAL INTERPOLATION")
    print("="*70)
    
    # Create output directory
    Path(CONFIG['output_dir']).mkdir(exist_ok=True, parents=True)
    
    # Load model
    device = torch.device(CONFIG['device'])
    model = load_model(CONFIG['model_path'], device)
    
    # Create spatial grid
    grid_x, grid_y = create_spatial_grid(CONFIG)
    
    # Load PINN predictions (long format)
    print(f"\n📊 Loading PINN predictions...")
    pinn_df = pd.read_csv(CONFIG['pinn_predictions'])
    pinn_df['timestamp'] = pd.to_datetime(pinn_df['t'] if 't' in pinn_df.columns else pinn_df['timestamp'])
    
    # Load sensor data
    print(f"📊 Loading sensor data...")
    sensor_df = pd.read_csv(CONFIG['sensor_data'])
    sensor_df['timestamp'] = pd.to_datetime(sensor_df['t'] if 't' in sensor_df.columns else sensor_df['timestamp'])
    
    # Load meteorology
    print(f"📊 Loading meteorology...")
    meteo_df = pd.read_csv(CONFIG['meteo_data'])
    meteo_df['timestamp'] = pd.to_datetime(meteo_df['t'] if 't' in meteo_df.columns else meteo_df['timestamp'])
    
    # Get forecast timestamps (already at T+3)
    forecast_times = sorted(list(
        set(sensor_df['timestamp']) & 
        set(pinn_df['timestamp'])
    ))
    
    print(f"✓ Found {len(forecast_times)} potential forecast timestamps")
    
    # Filter by available meteorology at prediction time T
    valid_forecasts = []
    for f_time in forecast_times:
        initial_time = f_time - pd.Timedelta(seconds=CONFIG['lead_time_sec'])
        if initial_time in meteo_df['timestamp'].values:
            valid_forecasts.append(f_time)
            
    print(f"✓ Found {len(valid_forecasts)} valid forecasts with matching meteorology")
    
    # Prepare sensor coordinates
    sensor_ids = list(SENSOR_LOCATIONS.keys())
    sensor_coords = [SENSOR_LOCATIONS[sid] for sid in sensor_ids]
    
    # Process each timestamp
    print(f"\n🔄 Processing {len(valid_forecasts)} timestamps...")
    
    all_results = []
    
    for f_time in tqdm(valid_forecasts, desc="Timestamps"):
        initial_time = f_time - pd.Timedelta(seconds=CONFIG['lead_time_sec'])
        
        # Get PINN predictions (Wide Format)
        pinn_row = pinn_df[pinn_df['timestamp'] == f_time]
        if len(pinn_row) == 0:
            continue
        pinn_row = pinn_row.iloc[0]
        
        pinn_at_sensors = []
        for sid in sensor_ids:
            col = f'sensor_{sid}'
            pinn_at_sensors.append(pinn_row.get(col, 0.0))
        
        # Get actual sensor readings (at forecast time f_time)
        sensor_row = sensor_df[sensor_df['timestamp'] == f_time]
        if len(sensor_row) == 0:
            continue
        
        sensor_readings = []
        for sid in sensor_ids:
            col = f'sensor_{sid}'
            val = sensor_row.iloc[0].get(col, 0.0)
            sensor_readings.append(val if not pd.isna(val) else 0.0)
        
        # Get meteorology (at prediction time initial_time)
        meteo_row = meteo_df[meteo_df['timestamp'] == initial_time]
        if len(meteo_row) == 0:
            continue
        meteo_row = meteo_row.iloc[0]
        
        wind_u = meteo_row['wind_u']
        wind_v = meteo_row['wind_v']
        D = meteo_row['D']
        
        # Create temporal features (for forecast time f_time)
        hour = f_time.hour
        day_of_week = f_time.dayofweek
        month = f_time.month
        is_weekend = float(day_of_week >= 5)
        
        temporal = [
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * day_of_week / 7),
            np.cos(2 * np.pi * day_of_week / 7),
            is_weekend,
            month / 12.0
        ]
        
        # Prepare tensors
        current_sensors_t = torch.FloatTensor([sensor_readings]).to(device)
        pinn_predictions_t = torch.FloatTensor([pinn_at_sensors]).to(device)
        wind_t = torch.FloatTensor([[wind_u, wind_v]]).to(device)
        diffusion_t = torch.FloatTensor([[D]]).to(device)
        temporal_t = torch.FloatTensor([temporal]).to(device)
        
        # Run NN2 to get 9 corrections
        with torch.no_grad():
            _, corrections = model(current_sensors_t, pinn_predictions_t, wind_t, diffusion_t, temporal_t)
        
        corrections_np = corrections.cpu().numpy()[0]
        
        # Interpolate corrections to full grid
        correction_field = interpolate_corrections(
            sensor_coords,
            corrections_np,
            grid_x,
            grid_y,
            method=CONFIG['interpolation_method']
        )
        
        # Store result
        all_results.append({
            'timestamp': f_time,
            'prediction_time': initial_time,
            'correction_field': correction_field,
            'corrections_at_sensors': corrections_np
        })
    
    # Save results
    print(f"\n💾 Saving results...")
    
    # Save as numpy archive
    np.savez_compressed(
        f"{CONFIG['output_dir']}/correction_fields.npz",
        timestamps=[r['timestamp'] for r in all_results],
        correction_fields=np.array([r['correction_field'] for r in all_results]),
        grid_x=grid_x,
        grid_y=grid_y,
        sensor_coords=sensor_coords,
        sensor_ids=sensor_ids
    )
    
    print(f"✓ Saved to {CONFIG['output_dir']}/correction_fields.npz")
    print(f"\n{'='*70}")
    print(f"✅ COMPLETE!")
    print(f"{'='*70}")
    print(f"\nGenerated {len(all_results)} full-domain correction fields")
    print(f"Grid shape: {grid_x.shape}")
    print(f"Interpolation method: {CONFIG['interpolation_method']}")


if __name__ == '__main__':
    process_full_domain()
