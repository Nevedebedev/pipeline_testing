#!/usr/bin/env python3
"""
PINN Bias Variance Analysis
===========================
Investigates if the ~26x overprediction factor is constant or variable.
Selected 30 random scenarios and compares Total PINN vs Total Actual.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import pandas as pd
import numpy as np
from pathlib import Path
import random
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    'sensor_file': 'sensors_final_synced.csv',
    'pinn_file': 'sensors_pinn_benzene_ppb_forecast.csv',
    'meteo_file': 'synced/BASF_Pasadena_synced_training_data.csv',
}

def analyze_bias_variance(n_scenarios=30):
    print(f"📊 Loading data for {n_scenarios} scenarios...")
    
    # Load data
    sensors_df = pd.read_csv(CONFIG['sensor_file'])
    sensors_df['t'] = pd.to_datetime(sensors_df['t'])
    
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    # Identify sensor columns
    sensor_cols = [col for col in sensors_df.columns if col.startswith('sensor_')]
    
    # Align on common timestamps
    common_times = sorted(list(set(sensors_df['t']) & set(pinn_df['t'])))
    
    # Selection: scenarios with valid sensor data
    valid_times = []
    for t in common_times:
        row = sensors_df[sensors_df['t'] == t].iloc[0]
        if np.any(row[sensor_cols].values.astype(float) > 0):
            valid_times.append(t)
            
    print(f"  Found {len(valid_times)} valid timestamps with sensor data.")
    test_times = random.sample(valid_times, min(n_scenarios, len(valid_times)))
    
    results = []
    
    print("\n" + "="*80)
    print(f"{'TIMESTAMP':<20} {'ACTUAL TOTAL':<15} {'PINN TOTAL':<15} {'RATIO (P/A)':<15}")
    print("="*80)
    
    for t in sorted(test_times):
        s_row = sensors_df[sensors_df['t'] == t].iloc[0][sensor_cols].values.astype(float)
        p_row = pinn_df[pinn_df['t'] == t].iloc[0][sensor_cols].values.astype(float)
        
        # Calculate totals
        actual_total = np.nansum(s_row[s_row > 0])
        pinn_total = np.nansum(p_row)
        
        ratio = pinn_total / actual_total if actual_total > 0 else np.nan
        
        if not np.isnan(ratio):
            print(f"{str(t):<20} {actual_total:<15.3f} {pinn_total:<15.3f} {ratio:<15.2f}x")
            results.append({
                'timestamp': t,
                'actual_total': actual_total,
                'pinn_total': pinn_total,
                'ratio': ratio
            })

    results_df = pd.DataFrame(results)
    
    # Statistics
    mean_ratio = results_df['ratio'].mean()
    median_ratio = results_df['ratio'].median()
    std_ratio = results_df['ratio'].std()
    cv_ratio = (std_ratio / mean_ratio) * 100 if mean_ratio > 0 else 0
    
    print("="*80)
    print(f"STATISTICS FOR {len(results_df)} SCENARIOS:")
    print(f"  Mean Ratio:     {mean_ratio:.2f}x")
    print(f"  Median Ratio:   {median_ratio:.2f}x")
    print(f"  Std Deviation:  {std_ratio:.2f}x")
    print(f"  Coeff of Var:   {cv_ratio:.1f}%")
    print(f"  Min/Max Ratio:  {results_df['ratio'].min():.2f}x / {results_df['ratio'].max():.2f}x")
    print("="*80)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.hist(results_df['ratio'], bins=15, color='skyblue', edgecolor='black')
    plt.axvline(mean_ratio, color='red', linestyle='--', label=f'Mean: {mean_ratio:.2f}x')
    plt.axvline(median_ratio, color='green', linestyle='-', label=f'Median: {median_ratio:.2f}x')
    plt.title(f'Distribution of PINN/Actual Concentration Ratio ({len(results)} scenarios)')
    plt.xlabel('Overprediction Factor (x)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(alpha=0.3)
    
    Path('validation/results/figures').mkdir(parents=True, exist_ok=True)
    plt.savefig('validation/results/figures/bias_variance_analysis.png')
    print(f"\n✅ Plot saved to: validation/results/figures/bias_variance_analysis.png")
    
    # Insight
    if cv_ratio < 20:
        print("\n💡 INSIGHT: The bias is relatively CONSTANT (CV < 20%).")
        print("   Suggests a systematic error in source emission rates (Q) or atmospheric stability.")
    else:
        print("\n💡 INSIGHT: The bias is highly VARIABLE (CV > 20%).")
        print("   Suggests the PINN fails to capture specific atmospheric conditions or wind-concentration relationships.")

if __name__ == '__main__':
    analyze_bias_variance(30)
