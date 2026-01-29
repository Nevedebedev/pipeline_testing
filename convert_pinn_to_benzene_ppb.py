#!/usr/bin/env python3
"""
Convert PINN 3-hour forecast predictions to benzene ppb units
by calibrating against Gaussian plume model predictions

PINN forecasts at time T+3 are calibrated to Gaussian predictions at T+3.
"""

import pandas as pd
import numpy as np
from scipy import stats

# Benzene properties
BENZENE_MW = 78.11  # g/mol
# At 25°C, 1 atm: 1 ppb benzene = MW/24.45 μg/m³ = 78.11/24.45 = 3.195 μg/m³

def calibrate_to_gaussian(pinn_vals, gaussian_ppb_vals):
    """Find best linear scaling to match Gaussian predictions"""
    # Remove NaN
    valid_mask = ~(np.isnan(pinn_vals) | np.isnan(gaussian_ppb_vals))
    pinn_clean = pinn_vals[valid_mask]
    gaussian_clean = gaussian_ppb_vals[valid_mask]
    
    if len(pinn_clean) < 2:
        return None, None, None
    
    # Least squares: gaussian_ppb = a * pinn + b
    A = np.vstack([pinn_clean, np.ones(len(pinn_clean))]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, gaussian_clean, rcond=None)
    a, b = coeffs
    
    # Evaluate
    predicted = a * pinn_clean + b
    corr = stats.pearsonr(gaussian_clean, predicted)[0]
    mae = np.mean(np.abs(gaussian_clean - predicted))
    
    return a, b, {'corr': corr, 'mae': mae, 'n': len(pinn_clean)}


def main():
    print("Loading PINN and Gaussian predictions...")
    
    # Load PINN (wide format, with 3-hour forecast shift)
    pinn_df = pd.read_csv('sensors_pinn_superimposed_forecast.csv')
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    # Load Gaussian (long format)
    gaussian_long = pd.read_csv('total_superimposed_concentrations 2.csv')
    gaussian_long['t'] = pd.to_datetime(gaussian_long['t'])
    
    # Pivot Gaussian to wide format
    gaussian_df = gaussian_long.pivot(
        index='t',
        columns='sensor_id',
        values='total_phi_ppb'
    )
    gaussian_df.columns = [f'sensor_{int(col)}' for col in gaussian_df.columns]
    gaussian_df = gaussian_df.reset_index()
    
    print(f"PINN (3-hr forecast): {pinn_df.shape}")
    print(f"Gaussian: {gaussian_df.shape}")
    print(f"\n⏰ PINN timestamps represent T+3 forecast times")
    print(f"   Merging on matching timestamps (both at same future time)")
    
    # Merge for calibration
    # PINN already shifted to T+3, Gaussian is at actual time, so direct merge compares both at same time
    merged = pd.merge(pinn_df, gaussian_df, on='t', how='inner', suffixes=('_pinn', '_gaussian'))
    print(f"   Merged: {len(merged)} timestamps")
    
    # Find sensors
    pinn_sensors = [col.replace('sensor_', '') for col in pinn_df.columns if col.startswith('sensor_')]
    
    print("\n" + "="*80)
    print("CALIBRATING PINN TO GAUSSIAN (BENZENE PPB)")
    print("="*80)
    
    # Calibrate each sensor
    calibrations = {}
    for sensor_id in pinn_sensors:
        pinn_col = f'sensor_{sensor_id}_pinn'
        gaussian_col = f'sensor_{sensor_id}_gaussian'
        
        if pinn_col in merged.columns and gaussian_col in merged.columns:
            valid = merged[[pinn_col, gaussian_col]].dropna()
            
            if len(valid) > 1:
                a, b, metrics = calibrate_to_gaussian(
                    valid[pinn_col].values,
                    valid[gaussian_col].values
                )
                
                if a is not None:
                    calibrations[sensor_id] = {'a': a, 'b': b, **metrics}
                    print(f"\nSensor {sensor_id}:")
                    print(f"  Calibration: ppb = {a:.6f} * pinn + {b:.6f}")
                    print(f"  Correlation: {metrics['corr']:.4f}")
                    print(f"  MAE: {metrics['mae']:.3f} ppb")
    
    # Apply calibration to full PINN dataset
    print("\n" + "="*80)
    print("Applying calibration to convert to benzene ppb...")
    
    pinn_benzene_ppb = pinn_df.copy()
    
    for sensor_id, params in calibrations.items():
        col = f'sensor_{sensor_id}'
        if col in pinn_benzene_ppb.columns:
            # Apply linear transformation
            pinn_benzene_ppb[col] = params['a'] * pinn_benzene_ppb[col] + params['b']
            
            # Clip negative to zero (concentrations can't be negative)
            pinn_benzene_ppb[col] = pinn_benzene_ppb[col].clip(lower=0)
    
    # Save
    output_file = 'sensors_pinn_benzene_ppb_forecast.csv'  # 3-hour forecast
    pinn_benzene_ppb.to_csv(output_file, index=False)
    
    print(f"\nSaved to: {output_file}")
    
    # Summary
    print("\n" + "="*80)
    print("PINN PREDICTIONS IN BENZENE PPB")
    print("-" * 80)
    
    for sensor_id in pinn_sensors:
        col = f'sensor_{sensor_id}'
        if col in pinn_benzene_ppb.columns:
            vals = pinn_benzene_ppb[col].dropna()
            if len(vals) > 0:
                print(f"\n{col}:")
                print(f"  Mean: {vals.mean():.3f} ppb")
                print(f"  Std:  {vals.std():.3f} ppb")
                print(f"  Range: [{vals.min():.3f}, {vals.max():.3f}] ppb")
    
    # Compare with Gaussian
    print("\n" + "="*80)
    print("COMPARISON: PINN vs GAUSSIAN (both in benzene ppb)")
    print("-" * 80)
    
    merged_final = pd.merge(pinn_benzene_ppb, gaussian_df, on='t', how='inner',
                           suffixes=('_pinn', '_gaussian'))
    
    for sensor_id in pinn_sensors[:3]:
        pinn_col = f'sensor_{sensor_id}_pinn'
        gauss_col = f'sensor_{sensor_id}_gaussian'
        
        if pinn_col in merged_final.columns and gauss_col in merged_final.columns:
            valid = merged_final[[pinn_col, gauss_col]].dropna()
            
            if len(valid) > 10:
                corr = stats.pearsonr(valid[pinn_col], valid[gauss_col])[0]
                mae = np.mean(np.abs(valid[pinn_col] - valid[gauss_col]))
                
                print(f"\nSensor {sensor_id}:")
                print(f"  Correlation: {corr:.4f}")
                print(f"  MAE: {mae:.3f} ppb")
                print(f"  PINN mean: {valid[pinn_col].mean():.3f} ppb")
                print(f"  Gaussian mean: {valid[gauss_col].mean():.3f} ppb")
    
    print("\n" + "="*80)
    
    # Save calibration parameters
    calib_df = pd.DataFrame([
        {'sensor_id': sid, **params} for sid, params in calibrations.items()
    ])
    calib_df.to_csv('pinn_to_gaussian_calibration_forecast.csv', index=False)
    print("Calibration parameters saved to: pinn_to_gaussian_calibration_forecast.csv")
    print("="*80)


if __name__ == '__main__':
    main()
