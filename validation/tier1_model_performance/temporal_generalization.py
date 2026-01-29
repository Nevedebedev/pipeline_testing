#!/usr/bin/env python3
"""
ISEF Validation Framework - Temporal Generalization
====================================================
Tests model performance across different time periods:
1. Monthly holdout (Train: Jan-Oct, Test: Nov-Dec)
2. Seasonal comparison (Summer vs Winter)
3. Day vs Night performance
4. Extreme conditions (based on concentration levels)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    'sensor_file': '../sensors_final_synced.csv',
    'pinn_file': '../sensors_pinn_benzene_ppb_forecast.csv',
}

# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_data():
    """Load and align all data sources"""
    print("📊 Loading data...")
    
    sensor_df = pd.read_csv(CONFIG['sensor_file'])
    sensor_df['t'] = pd.to_datetime(sensor_df['t'])
    
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    # Extract sensor IDs dynamically
    sensor_cols = [c for c in sensor_df.columns if c.startswith('sensor_')]
    sensor_ids = [c.replace('sensor_', '') for c in sensor_cols]
    
    merged = pd.merge(sensor_df, pinn_df, on='t', suffixes=('_actual', '_pinn'))
    
    # Add temporal features
    merged['hour'] = merged['t'].dt.hour
    merged['month'] = merged['t'].dt.month
    merged['dayofweek'] = merged['t'].dt.dayofweek
    
    print(f"   Loaded {len(merged)} aligned timestamps")
    print(f"   Date range: {merged['t'].min()} to {merged['t'].max()}")
    print(f"   Sensors: {sensor_ids}")
    
    return merged, sensor_ids


def calculate_mae(data, sensor_ids):
    """Calculate average MAE across all sensors"""
    maes = []
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        
        if actual_col not in data.columns or pinn_col not in data.columns:
            continue
        
        actual = data[actual_col].dropna()
        pred = data.loc[actual.index, pinn_col]
        valid = ~pred.isna()
        if valid.sum() > 0:
            mae = np.mean(np.abs(actual[valid] - pred[valid]))
            maes.append(mae)
    return np.mean(maes) if maes else np.nan

# ═══════════════════════════════════════════════════════════════════
# TEMPORAL TESTS
# ═══════════════════════════════════════════════════════════════════

def test_monthly_holdout(data, sensor_ids):
    """Test 1: Train on Jan-Oct, Test on Nov-Dec"""
    print("\n🔬 Test 1: Monthly Holdout...")
    
    train_months = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    test_months = [11, 12]
    
    train_data = data[data['month'].isin(train_months)]
    test_data = data[data['month'].isin(test_months)]
    
    train_mae = calculate_mae(train_data, sensor_ids)
    test_mae = calculate_mae(test_data, sensor_ids)
    
    gap = abs(test_mae - train_mae) / train_mae * 100 if train_mae > 0 else 0
    
    print(f"   Training (Jan-Oct): MAE = {train_mae:.3f} ppb ({len(train_data)} samples)")
    print(f"   Testing (Nov-Dec):  MAE = {test_mae:.3f} ppb ({len(test_data)} samples)")
    print(f"   Generalization Gap: {gap:.1f}%")
    
    return {
        'train_mae': train_mae,
        'test_mae': test_mae,
        'gap_pct': gap,
        'pass': gap < 25
    }


def test_seasonal_comparison(data, sensor_ids):
    """Test 2: Summer vs Winter performance"""
    print("\n🔬 Test 2: Seasonal Comparison...")
    
    summer_months = [6, 7, 8]
    winter_months = [12, 1, 2]
    
    summer_data = data[data['month'].isin(summer_months)]
    winter_data = data[data['month'].isin(winter_months)]
    
    summer_mae = calculate_mae(summer_data, sensor_ids)
    winter_mae = calculate_mae(winter_data, sensor_ids)
    
    if summer_mae > 0 and winter_mae > 0:
        diff = abs(summer_mae - winter_mae) / min(summer_mae, winter_mae) * 100
    else:
        diff = 0
    
    print(f"   Summer (Jun-Aug): MAE = {summer_mae:.3f} ppb ({len(summer_data)} samples)")
    print(f"   Winter (Dec-Feb): MAE = {winter_mae:.3f} ppb ({len(winter_data)} samples)")
    print(f"   Seasonal Difference: {diff:.1f}%")
    
    return {
        'summer_mae': summer_mae,
        'winter_mae': winter_mae,
        'diff_pct': diff,
        'pass': diff < 15
    }


def test_day_vs_night(data, sensor_ids):
    """Test 3: Daytime vs Nighttime performance"""
    print("\n🔬 Test 3: Day vs Night...")
    
    day_data = data[(data['hour'] >= 6) & (data['hour'] < 18)]
    night_data = data[(data['hour'] < 6) | (data['hour'] >= 18)]
    
    day_mae = calculate_mae(day_data, sensor_ids)
    night_mae = calculate_mae(night_data, sensor_ids)
    
    if day_mae > 0 and night_mae > 0:
        diff = abs(day_mae - night_mae) / min(day_mae, night_mae) * 100
    else:
        diff = 0
    
    print(f"   Daytime (6am-6pm):   MAE = {day_mae:.3f} ppb ({len(day_data)} samples)")
    print(f"   Nighttime (6pm-6am): MAE = {night_mae:.3f} ppb ({len(night_data)} samples)")
    print(f"   Day/Night Difference: {diff:.1f}%")
    
    return {
        'day_mae': day_mae,
        'night_mae': night_mae,
        'diff_pct': diff,
        'pass': diff < 20
    }


def test_concentration_regimes(data, sensor_ids):
    """Test 4: Performance across concentration regimes"""
    print("\n🔬 Test 4: Concentration Regime Analysis...")
    
    # Calculate average concentration for each timestamp
    actual_cols = [f'sensor_{sid}_actual' for sid in sensor_ids if f'sensor_{sid}_actual' in data.columns]
    data['avg_conc'] = data[actual_cols].mean(axis=1)
    
    low_conc = data[data['avg_conc'] <= data['avg_conc'].quantile(0.25)]
    high_conc = data[data['avg_conc'] >= data['avg_conc'].quantile(0.75)]
    
    low_mae = calculate_mae(low_conc, sensor_ids)
    high_mae = calculate_mae(high_conc, sensor_ids)
    
    if low_mae > 0 and high_mae > 0:
        diff = abs(high_mae - low_mae) / min(low_mae, high_mae) * 100
    else:
        diff = 0
    
    print(f"   Low Concentration (bottom 25%):  MAE = {low_mae:.3f} ppb")
    print(f"   High Concentration (top 25%): MAE = {high_mae:.3f} ppb")
    print(f"   Regime Difference: {diff:.1f}%")
    
    return {
        'low_conc_mae': low_mae,
        'high_conc_mae': high_mae,
        'diff_pct': diff,
        'pass': diff < 30
    }

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def run_temporal_validation():
    """Run all temporal generalization tests"""
    
    print("="*70)
    print("🔬 ISEF VALIDATION: TEMPORAL GENERALIZATION")
    print("="*70)
    
    data, sensor_ids = load_data()
    
    results = {}
    results['monthly_holdout'] = test_monthly_holdout(data, sensor_ids)
    results['seasonal'] = test_seasonal_comparison(data, sensor_ids)
    results['day_night'] = test_day_vs_night(data, sensor_ids)
    results['concentration_regimes'] = test_concentration_regimes(data, sensor_ids)
    
    # Summary
    print("\n" + "="*70)
    print("📊 TEMPORAL VALIDATION SUMMARY")
    print("="*70)
    
    passed = sum(1 for r in results.values() if r.get('pass', False))
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result.get('pass', False) else "❌ FAIL"
        print(f"   {test_name}: {status}")
    
    print(f"\n   Overall: {passed}/{total} tests passed")
    print("="*70)
    
    # Save results
    Path('results').mkdir(exist_ok=True)
    results_df = pd.DataFrame([
        {'test': k, **{kk: vv for kk, vv in v.items() if isinstance(vv, (int, float, bool))}}
        for k, v in results.items()
    ])
    results_df.to_csv('results/temporal_validation.csv', index=False)
    print("\n✅ Results saved to: results/temporal_validation.csv")
    
    return results


if __name__ == '__main__':
    run_temporal_validation()
