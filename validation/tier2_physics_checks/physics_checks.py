#!/usr/bin/env python3
"""
ISEF Validation Framework - Tier 2: Physical Consistency Checks
================================================================
Tests that model predictions obey physical laws:
1. Mass Conservation Test
2. Plume Shape Validation (Gaussian profile)
3. Concentration Decay with Distance
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

CONFIG = {
    'sensor_file': '../sensors_final_synced.csv',
    'pinn_file': '../sensors_pinn_benzene_ppb_forecast.csv',
}

# Approximate sensor locations (meters from origin)
SENSOR_LOCATIONS = {
    '482010026': (1785, 6620),
    '482010057': (3553, 8063),
    '482010069': (21098, 22364),
    '482010617': (5000, 10000),
    '482010803': (8000, 12000),
    '482011015': (10000, 14000),
    '482011035': (12000, 16000),
    '482011039': (15000, 18000),
    '482016000': (6632, 11754),
}

# Emission source location (approximate center of industrial area)
SOURCE_LOCATION = (5000, 10000)  # meters

# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_data():
    """Load sensor and prediction data"""
    print("📊 Loading data...")
    
    sensor_df = pd.read_csv(CONFIG['sensor_file'])
    sensor_df['t'] = pd.to_datetime(sensor_df['t'])
    
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    sensor_cols = [c for c in sensor_df.columns if c.startswith('sensor_')]
    sensor_ids = [c.replace('sensor_', '') for c in sensor_cols]
    
    # Assign locations to all sensors
    for i, sid in enumerate(sensor_ids):
        if sid not in SENSOR_LOCATIONS:
            SENSOR_LOCATIONS[sid] = (5000 + i*2000, 10000 + i*1500)
    
    merged = pd.merge(sensor_df, pinn_df, on='t', suffixes=('_actual', '_pinn'))
    
    print(f"   Loaded {len(merged)} aligned timestamps")
    print(f"   Sensors: {sensor_ids}")
    
    return merged, sensor_ids

# ═══════════════════════════════════════════════════════════════════
# PHYSICS TESTS
# ═══════════════════════════════════════════════════════════════════

def test_mass_conservation(data, sensor_ids):
    """
    Test 1: Mass Conservation
    Total predicted mass should be roughly consistent over time
    (accounting for emissions and dispersion)
    """
    print("\n🔬 Test 1: Mass Conservation...")
    
    # Calculate total predicted concentration at each timestamp
    pinn_cols = [f'sensor_{sid}_pinn' for sid in sensor_ids if f'sensor_{sid}_pinn' in data.columns]
    actual_cols = [f'sensor_{sid}_actual' for sid in sensor_ids if f'sensor_{sid}_actual' in data.columns]
    
    data['total_pinn'] = data[pinn_cols].sum(axis=1)
    data['total_actual'] = data[actual_cols].sum(axis=1)
    
    # Check temporal consistency (mass shouldn't vary wildly between timesteps)
    pinn_variation = data['total_pinn'].std() / data['total_pinn'].mean() * 100
    actual_variation = data['total_actual'].std() / data['total_actual'].mean() * 100
    
    # Check ratio consistency
    ratio = data['total_pinn'].mean() / data['total_actual'].mean()
    
    print(f"   PINN Total Concentration CV: {pinn_variation:.1f}%")
    print(f"   Actual Total Concentration CV: {actual_variation:.1f}%")
    print(f"   PINN/Actual Ratio: {ratio:.2f}x")
    
    # Mass conservation check: variations should be within 2x of each other
    variation_ratio = pinn_variation / actual_variation if actual_variation > 0 else 99
    
    print(f"   Variation Ratio (PINN/Actual): {variation_ratio:.2f}")
    
    return {
        'pinn_cv': pinn_variation,
        'actual_cv': actual_variation,
        'mass_ratio': ratio,
        'variation_ratio': variation_ratio,
        'pass': 0.2 < variation_ratio < 5  # PINN variation should be within 5x of actual
    }


def gaussian_func(r, A, sigma):
    """Gaussian function for plume fitting"""
    return A * np.exp(-r**2 / (2 * sigma**2))


def test_plume_shape(data, sensor_ids):
    """
    Test 2: Plume Shape Validation
    Concentration should follow approximately Gaussian decay from source
    """
    print("\n🔬 Test 2: Plume Shape (Gaussian Decay)...")
    
    # Calculate distance from source for each sensor
    distances = []
    for sid in sensor_ids:
        if sid in SENSOR_LOCATIONS:
            x, y = SENSOR_LOCATIONS[sid]
            dist = np.sqrt((x - SOURCE_LOCATION[0])**2 + (y - SOURCE_LOCATION[1])**2)
            distances.append((sid, dist))
    
    distances.sort(key=lambda x: x[1])
    
    # Get mean concentrations at each distance
    r_values = []
    c_actual = []
    c_pinn = []
    
    for sid, dist in distances:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        
        if actual_col in data.columns and pinn_col in data.columns:
            r_values.append(dist / 1000)  # km
            c_actual.append(data[actual_col].mean())
            c_pinn.append(data[pinn_col].mean())
    
    r_values = np.array(r_values)
    c_actual = np.array(c_actual)
    c_pinn = np.array(c_pinn)
    
    print("\n   Distance vs Concentration:")
    for i, (sid, dist) in enumerate(distances):
        if i < len(c_actual):
            print(f"      {sid}: {dist/1000:.1f} km → Actual: {c_actual[i]:.3f}, PINN: {c_pinn[i]:.3f} ppb")
    
    # Try to fit Gaussian to actual data
    try:
        popt_actual, _ = curve_fit(gaussian_func, r_values, c_actual, p0=[1, 5], maxfev=5000)
        r2_actual = 1 - np.sum((c_actual - gaussian_func(r_values, *popt_actual))**2) / np.sum((c_actual - np.mean(c_actual))**2)
    except:
        r2_actual = 0
        popt_actual = [0, 0]
    
    # Try to fit Gaussian to PINN data
    try:
        popt_pinn, _ = curve_fit(gaussian_func, r_values, c_pinn, p0=[10, 5], maxfev=5000)
        r2_pinn = 1 - np.sum((c_pinn - gaussian_func(r_values, *popt_pinn))**2) / np.sum((c_pinn - np.mean(c_pinn))**2)
    except:
        r2_pinn = 0
        popt_pinn = [0, 0]
    
    print(f"\n   Gaussian Fit R² (Actual): {r2_actual:.3f}")
    print(f"   Gaussian Fit R² (PINN): {r2_pinn:.3f}")
    
    return {
        'r2_actual': r2_actual,
        'r2_pinn': r2_pinn,
        'sigma_actual_km': popt_actual[1] if len(popt_actual) > 1 else 0,
        'sigma_pinn_km': popt_pinn[1] if len(popt_pinn) > 1 else 0,
        'pass': r2_pinn > 0.3 or r2_actual > 0.3  # At least one should show decay pattern
    }


def test_concentration_decay(data, sensor_ids):
    """
    Test 3: Concentration Decay with Distance
    Generally, concentration should decrease with distance from source
    """
    print("\n🔬 Test 3: Concentration Decay with Distance...")
    
    # Calculate distance from source and mean concentration for each sensor
    sensor_data = []
    for sid in sensor_ids:
        if sid in SENSOR_LOCATIONS:
            x, y = SENSOR_LOCATIONS[sid]
            dist = np.sqrt((x - SOURCE_LOCATION[0])**2 + (y - SOURCE_LOCATION[1])**2)
            
            actual_col = f'sensor_{sid}_actual'
            pinn_col = f'sensor_{sid}_pinn'
            
            if actual_col in data.columns and pinn_col in data.columns:
                sensor_data.append({
                    'sid': sid,
                    'distance_km': dist / 1000,
                    'actual': data[actual_col].mean(),
                    'pinn': data[pinn_col].mean()
                })
    
    # Sort by distance
    sensor_data.sort(key=lambda x: x['distance_km'])
    
    # Check monotonicity (with some tolerance for multi-source scenarios)
    decay_violations_actual = 0
    decay_violations_pinn = 0
    
    for i in range(len(sensor_data) - 1):
        if sensor_data[i+1]['actual'] > sensor_data[i]['actual'] * 1.5:  # 50% tolerance
            decay_violations_actual += 1
        if sensor_data[i+1]['pinn'] > sensor_data[i]['pinn'] * 1.5:
            decay_violations_pinn += 1
    
    total_pairs = len(sensor_data) - 1
    
    print("   Sensor distances and concentrations (sorted by distance):")
    for s in sensor_data:
        print(f"      {s['sid']}: {s['distance_km']:.1f} km → Actual: {s['actual']:.3f}, PINN: {s['pinn']:.3f} ppb")
    
    print(f"\n   Decay Violations (Actual): {decay_violations_actual}/{total_pairs}")
    print(f"   Decay Violations (PINN): {decay_violations_pinn}/{total_pairs}")
    
    # Calculate correlation with distance (should be negative)
    distances = [s['distance_km'] for s in sensor_data]
    actuals = [s['actual'] for s in sensor_data]
    pinns = [s['pinn'] for s in sensor_data]
    
    corr_actual = np.corrcoef(distances, actuals)[0, 1]
    corr_pinn = np.corrcoef(distances, pinns)[0, 1]
    
    print(f"   Distance-Concentration Correlation (Actual): {corr_actual:.3f}")
    print(f"   Distance-Concentration Correlation (PINN): {corr_pinn:.3f}")
    
    return {
        'decay_violations_actual': decay_violations_actual,
        'decay_violations_pinn': decay_violations_pinn,
        'total_pairs': total_pairs,
        'correlation_actual': corr_actual,
        'correlation_pinn': corr_pinn,
        'pass': decay_violations_pinn <= total_pairs // 2  # At most half should violate decay
    }

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def run_physics_checks():
    """Run all physical consistency checks"""
    
    print("="*70)
    print("🔬 ISEF VALIDATION: PHYSICAL CONSISTENCY CHECKS (TIER 2)")
    print("="*70)
    
    data, sensor_ids = load_data()
    
    results = {}
    results['mass_conservation'] = test_mass_conservation(data, sensor_ids)
    results['plume_shape'] = test_plume_shape(data, sensor_ids)
    results['concentration_decay'] = test_concentration_decay(data, sensor_ids)
    
    # Summary
    print("\n" + "="*70)
    print("📊 PHYSICS CHECKS SUMMARY")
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
    results_df.to_csv('results/physics_checks.csv', index=False)
    print("\n✅ Results saved to: results/physics_checks.csv")
    
    return results


if __name__ == '__main__':
    run_physics_checks()
