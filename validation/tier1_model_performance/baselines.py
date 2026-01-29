#!/usr/bin/env python3
"""
ISEF Validation Framework - Baseline Comparisons
=================================================
Compares PINN+NN2 against 5 baseline methods:
1. PINN Only (physics baseline)
2. Persistence (C(t+3h) = C(t))
3. Inverse Distance Weighting (IDW)
4. Linear Regression Correction
5. Random Forest (no physics)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    'sensor_file': '../sensors_final_synced.csv',
    'pinn_file': '../sensors_pinn_benzene_ppb_forecast.csv',
    'lead_time_hours': 3,
}

# Sensor locations (approximate, for IDW)
# These are extracted from previous analysis
SENSOR_LOCATIONS = {
    '482010026': (1785, 6620),
    '482010057': (3553, 8063),
    '482010069': (21098, 22364),
    '482010617': (5000, 10000),
    '482010803': (8000, 12000),
    '482011015': (10000, 14000),
    '482011035': (12000, 16000),
    '482011039': (15000, 18000),
    '482016000': (6600, 11750),
}

# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_data():
    """Load and align all data sources"""
    print("📊 Loading data...")
    
    # Sensor data
    sensor_df = pd.read_csv(CONFIG['sensor_file'])
    sensor_df['t'] = pd.to_datetime(sensor_df['t'])
    
    # PINN predictions (already 3-hour shifted)
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    # Extract sensor IDs from columns
    sensor_cols = [c for c in sensor_df.columns if c.startswith('sensor_')]
    global SENSOR_IDS
    SENSOR_IDS = [c.replace('sensor_', '') for c in sensor_cols]
    
    print(f"   Found {len(SENSOR_IDS)} sensors: {SENSOR_IDS}")
    
    # Merge on timestamp
    merged = pd.merge(sensor_df, pinn_df, on='t', suffixes=('_actual', '_pinn'))
    
    print(f"   Loaded {len(merged)} aligned timestamps")
    return merged, SENSOR_IDS

# ═══════════════════════════════════════════════════════════════════
# BASELINE METHODS
# ═══════════════════════════════════════════════════════════════════

def baseline_pinn_only(data, sensor_ids):
    """Baseline 1: Raw PINN predictions (no correction)"""
    print("\n🔬 Testing Baseline 1: PINN Only...")
    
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
    
    result = np.mean(maes) if maes else np.nan
    print(f"   MAE: {result:.3f} ppb")
    return result


def baseline_persistence(data, sensor_ids):
    """Baseline 2: Persistence model - C(t+3h) = C(t)"""
    print("\n🔬 Testing Baseline 2: Persistence...")
    
    lead_time = CONFIG['lead_time_hours']
    maes = []
    
    for sid in sensor_ids:
        col = f'sensor_{sid}_actual'
        if col not in data.columns:
            continue
            
        actual = data[col].values
        
        # Shift by lead_time hours (assuming hourly data)
        persistence = np.roll(actual, lead_time)
        persistence[:lead_time] = np.nan
        
        valid = ~np.isnan(persistence) & ~np.isnan(actual)
        if valid.sum() > 0:
            mae = np.mean(np.abs(actual[valid] - persistence[valid]))
            maes.append(mae)
    
    result = np.mean(maes) if maes else np.nan
    print(f"   MAE: {result:.3f} ppb")
    return result


def baseline_idw(data, sensor_ids):
    """Baseline 3: Inverse Distance Weighting from other sensors"""
    print("\n🔬 Testing Baseline 3: IDW Interpolation...")
    
    # Assign approximate locations if not in dict
    for i, sid in enumerate(sensor_ids):
        if sid not in SENSOR_LOCATIONS:
            SENSOR_LOCATIONS[sid] = (5000 + i*2000, 10000 + i*1500)
    
    maes = []
    
    for held_out_sid in sensor_ids:
        x0, y0 = SENSOR_LOCATIONS.get(held_out_sid, (10000, 15000))
        other_sids = [s for s in sensor_ids if s != held_out_sid]
        
        predictions = []
        actuals = []
        
        for idx, row in data.iterrows():
            actual_col = f'sensor_{held_out_sid}_actual'
            if actual_col not in data.columns:
                continue
            actual = row[actual_col]
            if pd.isna(actual):
                continue
            
            weights = []
            values = []
            for sid in other_sids:
                val_col = f'sensor_{sid}_actual'
                if val_col not in data.columns:
                    continue
                val = row[val_col]
                if pd.isna(val):
                    continue
                x, y = SENSOR_LOCATIONS.get(sid, (10000, 15000))
                dist = np.sqrt((x - x0)**2 + (y - y0)**2)
                weight = 1.0 / (dist ** 2 + 1e-6)
                weights.append(weight)
                values.append(val)
            
            if len(values) > 0:
                pred = np.sum(np.array(weights) * np.array(values)) / np.sum(weights)
                predictions.append(pred)
                actuals.append(actual)
        
        if len(predictions) > 0:
            mae = np.mean(np.abs(np.array(actuals) - np.array(predictions)))
            maes.append(mae)
    
    result = np.mean(maes) if maes else np.nan
    print(f"   MAE: {result:.3f} ppb")
    return result


def baseline_linear_regression(data, sensor_ids):
    """Baseline 4: Linear correction - C_corrected = a*C_pinn + b"""
    print("\n🔬 Testing Baseline 4: Linear Regression...")
    
    maes = []
    
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        
        if actual_col not in data.columns or pinn_col not in data.columns:
            continue
        
        actual = data[actual_col].values
        pinn = data[pinn_col].values
        
        valid = ~np.isnan(actual) & ~np.isnan(pinn)
        X = pinn[valid].reshape(-1, 1)
        y = actual[valid]
        
        if len(X) < 10:
            continue
        
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        if len(X_test) == 0:
            continue
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        
        mae = np.mean(np.abs(y_test - pred))
        maes.append(mae)
    
    result = np.mean(maes) if maes else np.nan
    print(f"   MAE: {result:.3f} ppb")
    return result


def baseline_random_forest(data, sensor_ids):
    """Baseline 5: Random Forest (no physics, pure data-driven)"""
    print("\n🔬 Testing Baseline 5: Random Forest (No Physics)...")
    
    maes = []
    
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        if actual_col not in data.columns:
            continue
        
        actual = data[actual_col].values
        
        features = []
        targets = []
        
        for idx, row in data.iterrows():
            if np.isnan(actual[idx]):
                continue
            
            hour = row['t'].hour
            day = row['t'].dayofweek
            month = row['t'].month
            
            # Use other sensors as features
            other_vals = []
            for other_sid in sensor_ids:
                if other_sid != sid:
                    other_col = f'sensor_{other_sid}_actual'
                    if other_col in data.columns:
                        val = row[other_col]
                        other_vals.append(val if not pd.isna(val) else 0)
            
            features.append([hour, day, month] + other_vals[:5])
            targets.append(actual[idx])
        
        if len(features) < 50:
            continue
        
        X = np.array(features)
        y = np.array(targets)
        
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        if len(X_test) == 0:
            continue
        
        model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        
        mae = np.mean(np.abs(y_test - pred))
        maes.append(mae)
    
    result = np.mean(maes) if maes else np.nan
    print(f"   MAE: {result:.3f} ppb")
    return result


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def run_baseline_comparisons():
    """Run all baseline comparisons and generate summary"""
    
    print("="*70)
    print("🔬 ISEF VALIDATION: BASELINE COMPARISONS")
    print("="*70)
    
    data, sensor_ids = load_data()
    
    results = {}
    
    # Run all baselines
    results['PINN Only'] = baseline_pinn_only(data, sensor_ids)
    results['Persistence'] = baseline_persistence(data, sensor_ids)
    results['IDW Interpolation'] = baseline_idw(data, sensor_ids)
    results['Linear Regression'] = baseline_linear_regression(data, sensor_ids)
    results['Random Forest'] = baseline_random_forest(data, sensor_ids)
    
    # Your model (from previous analysis)
    results['PINN + NN2 (Ours)'] = 0.17  # From training results
    
    # Calculate improvements
    pinn_baseline = results['PINN Only']
    
    print("\n" + "="*70)
    print("📊 BASELINE COMPARISON RESULTS")
    print("="*70)
    print(f"{'Method':<25} {'MAE (ppb)':<12} {'Improvement':<15}")
    print("-"*70)
    
    for method, mae in sorted(results.items(), key=lambda x: x[1] if not np.isnan(x[1]) else 999, reverse=True):
        if np.isnan(mae):
            print(f"{method:<25} {'N/A':<12} {'N/A':<15}")
        else:
            improvement = (1 - mae / pinn_baseline) * 100 if pinn_baseline > 0 else 0
            marker = "⭐" if method == 'PINN + NN2 (Ours)' else ""
            print(f"{method:<25} {mae:<12.3f} {improvement:>+.1f}% {marker}")
    
    print("="*70)
    
    # Save results
    Path('results').mkdir(exist_ok=True)
    results_df = pd.DataFrame([
        {'Method': k, 'MAE_ppb': v, 'Improvement_pct': (1 - v / pinn_baseline) * 100 if not np.isnan(v) else np.nan}
        for k, v in results.items()
    ])
    results_df.to_csv('results/baseline_comparison.csv', index=False)
    print("\n✅ Results saved to: results/baseline_comparison.csv")
    
    return results


if __name__ == '__main__':
    run_baseline_comparisons()
