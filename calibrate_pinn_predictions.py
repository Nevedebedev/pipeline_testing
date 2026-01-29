#!/usr/bin/env python3
"""
Apply optimal linear scaling to PINN 3-hour forecast predictions

PINN predictions at time T are forecasts for T+3 hours.
This script calibrates those forecasts against actual measurements at T+3.
"""

import pandas as pd
import numpy as np
from scipy import stats

def find_optimal_scaling(actual, pinn_raw):
    """Find best linear scaling: actual = a * pinn + b"""
    # Remove NaN
    valid_mask = ~(np.isnan(actual) | np.isnan(pinn_raw))
    actual_clean = actual[valid_mask]
    pinn_clean = pinn_raw[valid_mask]
    
    if len(actual_clean) < 2:
        return None, None, None
    
    # Least squares fit
    A = np.vstack([pinn_clean, np.ones(len(pinn_clean))]).T
    coeffs, residuals, _, _ = np.linalg.lstsq(A, actual_clean, rcond=None)
    a, b = coeffs
    
    # Evaluate correlation
    predicted = a * pinn_clean + b
    corr = stats.pearsonr(actual_clean, predicted)[0]
    mae = np.mean(np.abs(actual_clean - predicted))
    
    return a, b, {'corr': corr, 'mae': mae, 'n': len(actual_clean)}


def main():
    print("Loading datasets...")
    actual_df = pd.read_csv('sensors_final_synced.csv')
    pinn_df = pd.read_csv('sensors_pinn_superimposed_forecast.csv')  # 3-hour forecast data
    
    # Convert timestamps
    actual_df['t'] = pd.to_datetime(actual_df['t'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    print(f"\n⏰ PINN data contains 3-hour forecasts")
    print(f"   PINN forecast range: {pinn_df['t'].min()} to {pinn_df['t'].max()}")
    print(f"   Actual data range: {actual_df['t'].min()} to {actual_df['t'].max()}")
    print(f"   Merging on matching timestamps (PINN forecast time = Actual measurement time)")
    
    # Merge on timestamp
    # PINN timestamps already shifted to T+3, so direct merge compares forecast to actual
    merged = pd.merge(actual_df, pinn_df, on='t', how='inner', suffixes=('_actual', '_pinn'))
    
    print(f"   Matched timestamps: {len(merged)}")
    
    # Find sensors
    sensor_ids = [col.replace('sensor_', '').replace('_actual', '') 
                  for col in merged.columns if col.endswith('_actual')]
    
    print(f"\nFinding optimal scaling for {len(sensor_ids)} sensors...")
    print("="*80)
    
    # Find scaling for each sensor
    scalings = {}
    for sensor_id in sensor_ids:
        actual_col = f'sensor_{sensor_id}_actual'
        pinn_col = f'sensor_{sensor_id}_pinn'
        
        if actual_col in merged.columns and pinn_col in merged.columns:
            valid = merged[[actual_col, pinn_col]].dropna()
            
            if len(valid) > 0:
                a, b, metrics = find_optimal_scaling(
                    valid[actual_col].values,
                    valid[pinn_col].values
                )
                
                if a is not None:
                    scalings[sensor_id] = {'a': a, 'b': b, **metrics}
                    print(f"\nSensor {sensor_id}:")
                    print(f"  Scaling: actual = {a:.6f} * pinn + {b:.6f}")
                    print(f"  Correlation: {metrics['corr']:.4f}")
                    print(f"  MAE: {metrics['mae']:.3f} ppb")
                    print(f"  Samples: {metrics['n']}")
    
    # Apply scaling to full PINN dataset
    print("\n" + "="*80)
    print("Applying scaling to all PINN predictions...")
    
    calibrated_df = pinn_df.copy()
    
    for sensor_id, params in scalings.items():
        pinn_col = f'sensor_{sensor_id}'
        if pinn_col in calibrated_df.columns:
            # Apply linear transformation
            calibrated_df[pinn_col] = params['a'] * calibrated_df[pinn_col] + params['b']
            
            # Clip negative values to zero (concentrations can't be negative)
            calibrated_df[pinn_col] = calibrated_df[pinn_col].clip(lower=0)
    
    # Save calibrated predictions
    output_file = 'sensors_pinn_calibrated_forecast.csv'  # 3-hour forecast
    calibrated_df.to_csv(output_file, index=False)
    
    print(f"\nCalibrated predictions saved to: {output_file}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("CALIBRATED PREDICTIONS SUMMARY")
    print("-" * 80)
    
    for sensor_id in sensor_ids:
        col = f'sensor_{sensor_id}'
        if col in calibrated_df.columns:
            values = calibrated_df[col].dropna()
            if len(values) > 0:
                print(f"\n{col}:")
                print(f"  Mean: {values.mean():.3f} ppb")
                print(f"  Std:  {values.std():.3f} ppb")
                print(f"  Range: [{values.min():.3f}, {values.max():.3f}] ppb")
    
    # Compare with actual on overlapping timestamps
    print("\n" + "="*80)
    print("VALIDATION: Calibrated PINN vs Actual Measurements")
    print("-" * 80)
    
    merged_calib = pd.merge(actual_df, calibrated_df, on='t', how='inner', 
                            suffixes=('_actual', '_calibrated'))
    
    for sensor_id in sensor_ids[:3]:  # Show first 3 sensors
        actual_col = f'sensor_{sensor_id}_actual'
        calib_col = f'sensor_{sensor_id}_calibrated'
        
        if actual_col in merged_calib.columns and calib_col in merged_calib.columns:
            valid = merged_calib[[actual_col, calib_col]].dropna()
            
            if len(valid) > 10:
                corr = stats.pearsonr(valid[actual_col], valid[calib_col])[0]
                mae = np.mean(np.abs(valid[actual_col] - valid[calib_col]))
                
                print(f"\nSensor {sensor_id} ({len(valid)} samples):")
                print(f"  Correlation: {corr:.4f}")
                print(f"  MAE: {mae:.3f} ppb")
                print(f"  Actual mean: {valid[actual_col].mean():.3f} ppb")
                print(f"  Calibrated mean: {valid[calib_col].mean():.3f} ppb")
    
    print("\n" + "="*80)
    
    # Save scaling parameters
    scaling_params = pd.DataFrame([
        {'sensor_id': sid, **params} for sid, params in scalings.items()
    ])
    scaling_params.to_csv('pinn_scaling_parameters_forecast.csv', index=False)
    print("Scaling parameters saved to: pinn_scaling_parameters_forecast.csv")
    print("="*80)


if __name__ == '__main__':
    main()
