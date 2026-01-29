#!/usr/bin/env python3
"""
Compare sensors_pinn_superimposed.csv with total_superimposed_concentrations 2.csv
"""

import pandas as pd
import numpy as np
from scipy import stats

def main():
    print("Loading datasets...")
    
    # Load both datasets
    pinn = pd.read_csv('sensors_pinn_superimposed.csv')
    gaussian = pd.read_csv('total_superimposed_concentrations 2.csv')
    
    # Convert timestamps
    pinn['t'] = pd.to_datetime(pinn['t'])
    gaussian['t'] = pd.to_datetime(gaussian['t'])
    
    print(f"\nPINN predictions:")
    print(f"  Shape: {pinn.shape}")
    print(f"  Columns: {list(pinn.columns)}")
    print(f"  Date range: {pinn['t'].min()} to {pinn['t'].max()}")
    
    print(f"\nGaussian plume predictions:")
    print(f"  Shape: {gaussian.shape}")
    print(f"  Columns: {list(gaussian.columns)}")
    print(f"  Date range: {gaussian['t'].min()} to {gaussian['t'].max()}")
    
    # Merge on timestamp
    merged = pd.merge(pinn, gaussian, on='t', how='inner', suffixes=('_pinn', '_gaussian'))
    print(f"\nOverlapping timestamps: {len(merged):,}")
    
    # Find common sensors
    pinn_sensors = [col for col in pinn.columns if col.startswith('sensor_')]
    gaussian_sensors = [col for col in gaussian.columns if col.startswith('sensor_')]
    common_sensors = set([s.replace('sensor_', '') for s in pinn_sensors]) & \
                     set([s.replace('sensor_', '') for s in gaussian_sensors])
    
    print(f"\nCommon sensors: {len(common_sensors)}")
    print(f"Sensors: {sorted(common_sensors)}")
    
    print("\n" + "="*80)
    print("COMPARISON: PINN vs Gaussian Plume Model")
    print("="*80)
    
    for sensor_id in sorted(common_sensors):
        pinn_col = f'sensor_{sensor_id}_pinn'
        gaussian_col = f'sensor_{sensor_id}_gaussian'
        
        if pinn_col in merged.columns and gaussian_col in merged.columns:
            # Remove NaN
            valid = merged[[pinn_col, gaussian_col]].dropna()
            
            if len(valid) > 0:
                pinn_vals = valid[pinn_col].values
                gaussian_vals = valid[gaussian_col].values
                
                # Calculate correlation
                if len(valid) > 1:
                    corr = stats.pearsonr(pinn_vals, gaussian_vals)[0]
                else:
                    corr = np.nan
                
                # Calculate scale ratio
                scale_ratio = np.mean(np.abs(pinn_vals)) / np.mean(np.abs(gaussian_vals)) \
                              if np.mean(np.abs(gaussian_vals)) > 0 else np.nan
                
                print(f"\n{sensor_id} ({len(valid)} samples):")
                print(f"  PINN:     mean={pinn_vals.mean():.2f}, std={pinn_vals.std():.2f}, range=[{pinn_vals.min():.2f}, {pinn_vals.max():.2f}]")
                print(f"  Gaussian: mean={gaussian_vals.mean():.6e}, std={gaussian_vals.std():.6e}, range=[{gaussian_vals.min():.6e}, {gaussian_vals.max():.6e}]")
                print(f"  Correlation: {corr:.4f}")
                print(f"  Scale ratio (PINN/Gaussian): {scale_ratio:.2e}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("-" * 80)
    
    # Calculate overall statistics
    correlations = []
    for sensor_id in sorted(common_sensors):
        pinn_col = f'sensor_{sensor_id}_pinn'
        gaussian_col = f'sensor_{sensor_id}_gaussian'
        
        if pinn_col in merged.columns and gaussian_col in merged.columns:
            valid = merged[[pinn_col, gaussian_col]].dropna()
            if len(valid) > 1:
                corr = stats.pearsonr(valid[pinn_col], valid[gaussian_col])[0]
                if not np.isnan(corr):
                    correlations.append(corr)
    
    if correlations:
        print(f"Average correlation across sensors: {np.mean(correlations):.4f}")
        print(f"Best correlation: {np.max(correlations):.4f}")
        print(f"Worst correlation: {np.min(correlations):.4f}")
    
    print("\nKEY OBSERVATIONS:")
    print("  - PINN predictions are in model scale (~-2000)")
    print("  - Gaussian predictions are in physical units (kg/m³ or ppb)")
    print("  - Scale difference is ~10^9 to 10^12")
    print("  - Need to check if PINN and Gaussian correlate in pattern")
    print("="*80)

if __name__ == '__main__':
    main()
