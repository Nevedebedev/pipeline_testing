#!/usr/bin/env python3
"""
Three-Scenario Concentration Field Visualization

Compares:
1. Sensor-Only: Interpolated from 9 actual sensor measurements
2. PINN-Only: Raw PINN predictions
3. PINN + NN2: PINN corrected with NN2 corrections

This creates a side-by-side comparison for a single timestamp.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata, Rbf
from matplotlib.colors import LogNorm, Normalize
import torch
import torch.nn as nn
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    # Data files
    'sensor_file': 'sensors_final_synced.csv',
    'pinn_file_calibrated': 'sensors_pinn_benzene_ppb_forecast.csv',  # 3-hr forecast data
    'pinn_file_raw': 'total_superimposed_concentrations 2.csv',  # Full field
    'nn2_model': 'nn2_results_package-2/nn2_master_model.pth',  # Retrained NN2 in package-2
    
    # Spatial domain
    'x_min': 0,
    'x_max': 30000,
    'y_min': 0,
    'y_max': 30000,
    'resolution': 200,  # 200m for visualization
    
    # Which forecast timestamp to visualize (Time T+3)
    'test_timestamp': '2019-01-01 16:00:00',
    
    # Lead time in seconds (for display)
    'lead_time_sec': 10800,
    
    # Interpolation method
    'interpolation': 'cubic',  # 'cubic', 'linear', 'rbf'
}

# Sensor locations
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
# NN2 MODEL (for when we have it)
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
        return corrections


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 1: SENSOR-ONLY INTERPOLATION
# ═══════════════════════════════════════════════════════════════════

def create_sensor_field(sensor_data, grid_x, grid_y, method='rbf'):
    """
    Interpolate from 9 sensor measurements to full field
    
    Args:
        sensor_data: Dict {sensor_id: value}
        grid_x, grid_y: Meshgrid
        method: Interpolation method (default to rbf for full coverage)
    
    Returns:
        2D concentration field
    """
    sensor_ids = list(SENSOR_LOCATIONS.keys())
    sensor_coords = [SENSOR_LOCATIONS[sid] for sid in sensor_ids]
    sensor_values = [sensor_data.get(f'sensor_{sid}', 0.0) for sid in sensor_ids]
    
    sensor_x = np.array([c[0] for c in sensor_coords])
    sensor_y = np.array([c[1] for c in sensor_coords])
    sensor_vals = np.array(sensor_values)
    
    # Remove any NaN values
    valid_mask = ~np.isnan(sensor_vals)
    sensor_x = sensor_x[valid_mask]
    sensor_y = sensor_y[valid_mask]
    sensor_vals = sensor_vals[valid_mask]
    
    if len(sensor_vals) < 3:
        return np.zeros_like(grid_x)
    
    # Use Rbf for full-domain extrapolation
    rbf = Rbf(sensor_x, sensor_y, sensor_vals, function='multiquadric', smooth=0.1)
    field = rbf(grid_x, grid_y)
    
    # Clip negative values
    field = np.maximum(field, 0)
    
    return field


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 2: PINN-ONLY
# ═══════════════════════════════════════════════════════════════════

def create_pinn_field(pinn_df_calibrated, timestamp, grid_x, grid_y):
    """
    Create PINN concentration field from benzene-calibrated predictions
    Interpolates from 9 sensor predictions to full domain
    
    Args:
        pinn_df_calibrated: DataFrame with calibrated PINN (wide format)
        timestamp: Timestamp to extract
        grid_x, grid_y: Meshgrid
    
    Returns:
        2D concentration field
    """
    # Get row for timestamp
    pinn_row = pinn_df_calibrated[pinn_df_calibrated['timestamp'] == timestamp]
    
    if len(pinn_row) == 0:
        return np.zeros_like(grid_x)
    
    pinn_row = pinn_row.iloc[0]
    
    # Extract PINN values at 9 sensors
    sensor_ids = list(SENSOR_LOCATIONS.keys())
    sensor_coords = []
    pinn_vals = []
    
    for sid in sensor_ids:
        col = f'sensor_{sid}'
        if col in pinn_row.index:
            val = pinn_row[col]
            if not pd.isna(val):
                sensor_coords.append(SENSOR_LOCATIONS[sid])
                pinn_vals.append(val)
    
    if len(pinn_vals) < 3:
        return np.zeros_like(grid_x)
    
    # Interpolate to full grid using Rbf for full coverage
    sensor_x = np.array([c[0] for c in sensor_coords])
    sensor_y = np.array([c[1] for c in sensor_coords])
    vals = np.array(pinn_vals)
    
    rbf = Rbf(sensor_x, sensor_y, vals, function='multiquadric', smooth=0.1)
    field = rbf(grid_x, grid_y)
    
    field = np.maximum(field, 0)
    
    return field


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 3: PINN + NN2 CORRECTIONS
# ═══════════════════════════════════════════════════════════════════

def create_corrected_field(pinn_field, pinn_df_calibrated, sensor_data, meteo_data, timestamp, model_path, grid_x, grid_y):
    """
    Apply NN2 corrections to PINN field
    
    Args:
        pinn_field: Base PINN field (2D array)
        pinn_df_calibrated: Calibrated PINN at sensors
        sensor_data: Dict of sensor measurements
        meteo_data: Dict of meteorological data
        timestamp: Current timestamp
        model_path: Path to NN2 model
        grid_x, grid_y: Meshgrids
    
    Returns:
        Corrected 2D concentration field
    """
    if not Path(model_path).exists():
        print(f"⚠️  NN2 model not found at {model_path}")
        print("   Returning PINN field unchanged (Scenario 3 = Scenario 2 for now)")
        return pinn_field
    
    print(f"✅ Loading NN2 model from {model_path}")
    
    # Load model
    device = torch.device('cpu')
    model = NN2_CorrectionNetwork(n_sensors=9).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # Get PINN predictions at sensors
    pinn_row = pinn_df_calibrated[pinn_df_calibrated['timestamp'] == timestamp]
    if len(pinn_row) == 0:
        print("   No PINN data for timestamp, returning unchanged field")
        return pinn_field
    
    pinn_row = pinn_row.iloc[0]
    
    # Prepare inputs for NN2
    sensor_ids = list(SENSOR_LOCATIONS.keys())
    sensor_coords = []
    current_sensors = []
    pinn_predictions = []
    
    for sid in sensor_ids:
        col_sensor = f'sensor_{sid}'
        col_pinn = f'sensor_{sid}'
        
        # Actual sensor reading
        sensor_val = sensor_data.get(col_sensor, 0.0)
        if pd.isna(sensor_val):
            sensor_val = 0.0
        current_sensors.append(sensor_val)
        
        # PINN prediction
        pinn_val = pinn_row.get(col_pinn, 0.0)
        if pd.isna(pinn_val):
            pinn_val = 0.0
        pinn_predictions.append(pinn_val)
        
        sensor_coords.append(SENSOR_LOCATIONS[sid])
    
    # Meteorology
    wind_u = meteo_data.get('wind_u', 0.0)
    wind_v = meteo_data.get('wind_v', 0.0)
    D = meteo_data.get('D', 1.0)
    
    # Temporal features
    if isinstance(timestamp, str):
        timestamp = pd.to_datetime(timestamp)
    
    hour = timestamp.hour
    day_of_week = timestamp.dayofweek
    month = timestamp.month
    is_weekend = float(day_of_week >= 5)
    
    temporal = [
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
        is_weekend,
        month / 12.0
    ]
    
    # Create tensors (NOTE: Without normalization - if model was trained with scalers, this won't work correctly)
    current_sensors_t = torch.FloatTensor([current_sensors]).to(device)
    pinn_predictions_t = torch.FloatTensor([pinn_predictions]).to(device)
    wind_t = torch.FloatTensor([[wind_u, wind_v]]).to(device)
    diffusion_t = torch.FloatTensor([[D]]).to(device)
    temporal_t = torch.FloatTensor([temporal]).to(device)
    
    # Run NN2
    with torch.no_grad():
        corrections = model(current_sensors_t, pinn_predictions_t, wind_t, diffusion_t, temporal_t)
    
    corrections_np = corrections.cpu().numpy()[0]
    
    print(f"   NN2 corrections range: [{corrections_np.min():.3f}, {corrections_np.max():.3f}] ppb")
    
    # Interpolate corrections to full grid using Rbf
    sensor_x = np.array([c[0] for c in sensor_coords])
    sensor_y = np.array([c[1] for c in sensor_coords])
    
    rbf = Rbf(sensor_x, sensor_y, corrections_np, function='multiquadric', smooth=0.1)
    correction_field = rbf(grid_x, grid_y)
    
    # Apply corrections to PINN field
    corrected_field = pinn_field + correction_field
    
    # Clip negative values
    corrected_field = np.maximum(corrected_field, 0)
    
    return corrected_field


# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════

def visualize_three_scenarios(timestamp=None):
    """
    Create side-by-side comparison of three scenarios
    """
    if timestamp is None:
        timestamp = CONFIG['test_timestamp']
    
    print("\n" + "="*70)
    print("🎨 THREE-SCENARIO CONCENTRATION FIELD COMPARISON")
    print("="*70)
    print(f"\nForecast Time (T+3): {timestamp}")
    
    # Calculate initial time T
    timestamp_dt = pd.to_datetime(timestamp)
    initial_time = timestamp_dt - pd.Timedelta(seconds=CONFIG['lead_time_sec'])
    print(f"Prediction made at: {initial_time} (T)")
    
    # Create grid
    x = np.arange(CONFIG['x_min'], CONFIG['x_max'], CONFIG['resolution'])
    y = np.arange(CONFIG['y_min'], CONFIG['y_max'], CONFIG['resolution'])
    grid_x, grid_y = np.meshgrid(x, y)
    
    print(f"Grid: {grid_x.shape[0]} x {grid_x.shape[1]} points ({CONFIG['resolution']}m resolution)")
    
    print("\n📊 Loading data...")
    sensor_df = pd.read_csv(CONFIG['sensor_file'])
    sensor_df['timestamp'] = pd.to_datetime(sensor_df['t'] if 't' in sensor_df.columns else sensor_df['timestamp'])
    
    # Load calibrated PINN (in ppb)
    pinn_df_calibrated = pd.read_csv(CONFIG['pinn_file_calibrated'])
    pinn_df_calibrated['timestamp'] = pd.to_datetime(pinn_df_calibrated['t'] if 't' in pinn_df_calibrated.columns else pinn_df_calibrated['timestamp'])
    
    # Load meteorology
    meteo_file = 'synced/BASF_Pasadena_synced_training_data.csv'
    meteo_df = pd.read_csv(meteo_file)
    meteo_df['timestamp'] = pd.to_datetime(meteo_df['t'] if 't' in meteo_df.columns else meteo_df['timestamp'])
    
    # PINN forecast for time T+3 was made using conditions from time T
    # METEOROLOGY: Use conditions from prediction time (T)
    # PINN and SENSORS: Use values at forecast time (T+3)
    
    # Get sensor data for forecast time (T+3)
    sensor_row = sensor_df[sensor_df['timestamp'] == timestamp]
    if len(sensor_row) == 0:
        print(f"❌ No sensor data for forecast time {timestamp}")
        return
    
    sensor_data = sensor_row.iloc[0].to_dict()
    
    # Get meteorology for prediction time (T)
    meteo_row = meteo_df[meteo_df['timestamp'] == initial_time]
    if len(meteo_row) == 0:
        print(f"⚠️  No meteorology for prediction time {initial_time}, using defaults")
        meteo_data = {'wind_u': 0, 'wind_v': 0, 'D': 1.0}
    else:
        meteo_data = meteo_row.iloc[0].to_dict()
    
    # Create three fields
    print("\n🔄 Generating fields...")
    
    print("  1️⃣  Scenario 1: Sensor measurements (interpolated full field)...")
    field_sensor = create_sensor_field(sensor_data, grid_x, grid_y)
    
    print("  2️⃣  Scenario 2: PINN predictions (full field)...")
    field_pinn = create_pinn_field(pinn_df_calibrated, timestamp, grid_x, grid_y)
    
    print("  3️⃣  Scenario 3: PINN + NN2 corrections...")
    field_corrected = create_corrected_field(field_pinn, pinn_df_calibrated, sensor_data, meteo_data, 
                                             timestamp, CONFIG['nn2_model'], grid_x, grid_y)
    
    # Extract sensor positions and values
    sensor_ids = list(SENSOR_LOCATIONS.keys())
    sensor_x = [SENSOR_LOCATIONS[sid][0] for sid in sensor_ids]
    sensor_y = [SENSOR_LOCATIONS[sid][1] for sid in sensor_ids]
    sensor_vals = [sensor_data.get(f'sensor_{sid}', np.nan) for sid in sensor_ids]
    
    # Create visualization
    print("\n🎨 Creating visualization...")
    
    # INCREASE FIGURE SIZE: Making it much larger and taller to avoid "smooshing"
    fig, axes = plt.subplots(1, 3, figsize=(25, 10))
    
    # Unified colormap range across all panels and sensors
    # We find the global max across all data sources for consistency
    sensor_vals_arr = np.array([v for v in sensor_vals if not np.isnan(v)])
    
    vmin = 0
    vmax = max(
        np.nanmax(field_pinn),
        np.nanmax(field_corrected),
        np.max(sensor_vals_arr) if len(sensor_vals_arr) > 0 else 0
    )
    
    # Ensure vmax is at least a small positive number
    vmax = max(vmax, 1.0)
    
    # Always use linear scale for better visibility
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = 'YlOrRd'
    
    scenarios = [
        ('Sensor Measurements\n(Interpolated Field)', field_sensor),
        ('PINN Forecast\n(Advection-Diffusion)', field_pinn),
        ('PINN + NN2 Forecast\n(Corrected)', field_corrected)
    ]
    
    for idx, (ax, (title, field)) in enumerate(zip(axes, scenarios)):
        # Plot full concentration field using unified norm
        im = ax.contourf(grid_x, grid_y, field, levels=25, cmap=cmap, norm=norm)
        
        # Mark sensor locations with actual readings
        # BUBBLE SIZE INCREASED: s=300 for visibility
        # FILLED BUBBLES: Colored by actual measurement using unified norm
        ax.scatter(sensor_x, sensor_y, c=sensor_vals, s=300, 
                  marker='o', edgecolors='black', linewidths=2.0,
                  cmap=cmap, norm=norm, zorder=15)
        
        # Add a subtle background grid
        ax.grid(True, linestyle='--', alpha=0.3)
        
        ax.set_xlabel('Distance X (meters)', fontsize=14)
        ax.set_ylabel('Distance Y (meters)', fontsize=14)
        ax.set_title(title, fontsize=18, fontweight='bold', pad=15)
        ax.set_aspect('equal')
        
        # Clean up tick labels
        ax.tick_params(axis='both', which='major', labelsize=12)
    
    # Add colorbar at the bottom, ensuring it doesn't overlap
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation='horizontal', 
                       pad=0.12, aspect=60, shrink=0.7)
    cbar.set_label('Benzene Concentration (ppb)', fontsize=16, labelpad=15)
    cbar.ax.tick_params(labelsize=14)
    
    plt.suptitle(f'3-Hour Forecast Comparison\nForecast for {timestamp} (Made at {initial_time.strftime("%H:%M")})', 
                fontsize=24, fontweight='bold', y=1.05)
    
    # Precise layout adjustment
    plt.subplots_adjust(bottom=0.15, top=0.85, wspace=0.25)
    
    # Save with high quality
    output_file = 'three_scenario_comparison.png'
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"\n✅ Saved visualization to: {output_file}")
    
    # Print statistics
    print("\n" + "="*70)
    print("STATISTICS")
    print("="*70)
    print(f"\n{'Scenario':<30} {'Mean (ppb)':<15} {'Max (ppb)':<15} {'Std (ppb)':<15}")
    print("-"*70)
    sensor_vals_clean = [v for v in sensor_vals if not np.isnan(v)]
    print(f"{'Sensor Measurements':<30} {np.mean(sensor_vals_clean):<15.3f} {np.max(sensor_vals_clean):<15.3f} {np.std(sensor_vals_clean):<15.3f}")
    print(f"{'PINN (Advection-Diffusion)':<30} {np.nanmean(field_pinn):<15.3f} {np.nanmax(field_pinn):<15.3f} {np.nanstd(field_pinn):<15.3f}")
    print(f"{'PINN + NN2':<30} {np.nanmean(field_corrected):<15.3f} {np.nanmax(field_corrected):<15.3f} {np.nanstd(field_corrected):<15.3f}")
    print("="*70)
    
    plt.show()


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    visualize_three_scenarios()
