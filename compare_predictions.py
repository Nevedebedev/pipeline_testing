#!/usr/bin/env python3
"""
Compare Actual Sensor Measurements vs PINN Superimposed Predictions
"""

import pandas as pd
import numpy as np
from scipy import stats

def load_and_merge_data():
    """Load both datasets and merge on timestamp"""
    print("Loading datasets...")
    actual = pd.read_csv('sensors_final_synced.csv')
    pinn = pd.read_csv('sensors_pinn_superimposed.csv')
    
    # Convert timestamps
    actual['t'] = pd.to_datetime(actual['t'])
    pinn['t'] = pd.to_datetime(pinn['t'])
    
    # Merge on timestamp
    merged = pd.merge(actual, pinn, on='t', how='inner', suffixes=('_actual', '_pinn'))
    print(f"Merged {len(merged):,} overlapping timestamps\n")
    
    return merged, actual, pinn


def analyze_sensor(merged_df, sensor_id):
    """Analyze a single sensor"""
    actual_col = f'sensor_{sensor_id}_actual'
    pinn_col = f'sensor_{sensor_id}_pinn'
    
    if actual_col not in merged_df.columns or pinn_col not in merged_df.columns:
        return None
    
    # Remove NaN values
    valid = merged_df[[actual_col, pinn_col]].dropna()
    
    if len(valid) == 0:
        return None
    
    actual = valid[actual_col].values
    pinn = valid[pinn_col].values
    
    # Calculate statistics
    results = {
        'sensor_id': sensor_id,
        'n_samples': len(valid),
        'actual_mean': np.mean(actual),
        'actual_std': np.std(actual),
        'actual_min': np.min(actual),
        'actual_max': np.max(actual),
        'pinn_mean': np.mean(pinn),
        'pinn_std': np.std(pinn),
        'pinn_min': np.min(pinn),
        'pinn_max': np.max(pinn),
        'correlation': stats.pearsonr(actual, pinn)[0] if len(valid) > 1 else np.nan,
        'mae': np.mean(np.abs(actual - pinn)),
        'rmse': np.sqrt(np.mean((actual - pinn)**2)),
        'scale_ratio': np.mean(np.abs(pinn)) / np.mean(np.abs(actual)) if np.mean(np.abs(actual)) > 0 else np.nan
    }
    
    return results


def main():
    merged, actual, pinn = load_and_merge_data()
    
    # Get all sensor IDs
    sensor_ids = [col.replace('sensor_', '').replace('_actual', '') 
                  for col in merged.columns if col.endswith('_actual')]
    
    print("="*80)
    print("COMPARISON: ACTUAL vs PINN SUPERIMPOSED PREDICTIONS")
    print("="*80)
    print()
    
    # Analyze each sensor
    all_results = []
    for sensor_id in sensor_ids:
        results = analyze_sensor(merged, sensor_id)
        if results:
            all_results.append(results)
    
    # Create summary DataFrame
    summary = pd.DataFrame(all_results)
    
    # Display results
    print("SCALE COMPARISON")
    print("-" * 80)
    for _, row in summary.iterrows():
        print(f"\nSensor {row['sensor_id']} ({row['n_samples']} samples):")
        print(f"  Actual measurements (ppb):")
        print(f"    Mean: {row['actual_mean']:.3f} ± {row['actual_std']:.3f}")
        print(f"    Range: [{row['actual_min']:.3f}, {row['actual_max']:.3f}]")
        print(f"  PINN predictions (model scale):")
        print(f"    Mean: {row['pinn_mean']:.1f} ± {row['pinn_std']:.1f}")
        print(f"    Range: [{row['pinn_min']:.1f}, {row['pinn_max']:.1f}]")
        print(f"  Scale ratio (PINN/Actual): {row['scale_ratio']:.0f}x")
    
    print("\n" + "="*80)
    print("CORRELATION & ERROR METRICS")
    print("-" * 80)
    for _, row in summary.iterrows():
        print(f"\nSensor {row['sensor_id']}:")
        print(f"  Pearson correlation: {row['correlation']:.4f}")
        print(f"  MAE (direct):  {row['mae']:.1f}")
        print(f"  RMSE (direct): {row['rmse']:.1f}")
    
    print("\n" + "="*80)
    print("OVERALL SUMMARY")
    print("-" * 80)
    print(f"Average correlation across sensors: {summary['correlation'].mean():.4f}")
    print(f"Average scale ratio: {summary['scale_ratio'].mean():.0f}x")
    print()
    print("KEY FINDINGS:")
    print("  1. PINN predictions are in a different scale (likely log-transformed)")
    print("  2. Direct comparison shows large deviation due to scale mismatch")
    print("  3. Model outputs range from ~-2700 to ~-1100")
    print("  4. Actual measurements range from ~0 to ~133 ppb")
    print()
    print("RECOMMENDATION:")
    print("  Apply inverse transformation (e.g., exp, denormalization) to PINN")
    print("  outputs to convert to physical ppb units for meaningful comparison.")
    print("="*80)
    
    # Save summary
    summary.to_csv('comparison_summary.csv', index=False)
    print(f"\nDetailed summary saved to: comparison_summary.csv")


if __name__ == '__main__':
    main()
