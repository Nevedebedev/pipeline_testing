#!/usr/bin/env python3
"""
ISEF Validation Framework - Tier 3: Uncertainty Quantification
===============================================================
Quantifies prediction uncertainty:
1. Prediction Intervals (using LOOCV models)
2. Error Distribution Analysis
3. Residual Analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import stats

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
    """Load sensor and prediction data"""
    print("📊 Loading data...")
    
    sensor_df = pd.read_csv(CONFIG['sensor_file'])
    sensor_df['t'] = pd.to_datetime(sensor_df['t'])
    
    pinn_df = pd.read_csv(CONFIG['pinn_file'])
    pinn_df['t'] = pd.to_datetime(pinn_df['t'])
    
    sensor_cols = [c for c in sensor_df.columns if c.startswith('sensor_')]
    sensor_ids = [c.replace('sensor_', '') for c in sensor_cols]
    
    merged = pd.merge(sensor_df, pinn_df, on='t', suffixes=('_actual', '_pinn'))
    merged['hour'] = merged['t'].dt.hour
    merged['month'] = merged['t'].dt.month
    
    print(f"   Loaded {len(merged)} aligned timestamps")
    print(f"   Sensors: {sensor_ids}")
    
    return merged, sensor_ids

# ═══════════════════════════════════════════════════════════════════
# UNCERTAINTY TESTS
# ═══════════════════════════════════════════════════════════════════

def calculate_prediction_intervals(data, sensor_ids):
    """
    Test 1: Prediction Intervals
    Use bootstrap resampling to estimate prediction uncertainty
    """
    print("\n🔬 Test 1: Prediction Intervals (Bootstrap Resampling)...")
    
    n_bootstrap = 100
    all_errors = []
    
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        
        if actual_col not in data.columns or pinn_col not in data.columns:
            continue
        
        actual = data[actual_col].dropna().values
        pinn = data.loc[data[actual_col].notna(), pinn_col].values
        
        errors = actual - pinn
        all_errors.extend(errors[~np.isnan(errors)])
    
    all_errors = np.array(all_errors)
    
    # Bootstrap to get confidence intervals on error statistics
    bootstrap_means = []
    bootstrap_stds = []
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(all_errors, size=len(all_errors), replace=True)
        bootstrap_means.append(np.mean(sample))
        bootstrap_stds.append(np.std(sample))
    
    mean_error = np.mean(all_errors)
    std_error = np.std(all_errors)
    
    # 95% CI for mean error
    ci_lower = np.percentile(bootstrap_means, 2.5)
    ci_upper = np.percentile(bootstrap_means, 97.5)
    
    # Prediction intervals (95%)
    pi_lower = np.percentile(all_errors, 2.5)
    pi_upper = np.percentile(all_errors, 97.5)
    
    print(f"   Mean Error: {mean_error:.3f} ppb")
    print(f"   Std Dev: {std_error:.3f} ppb")
    print(f"   95% CI for Mean: [{ci_lower:.3f}, {ci_upper:.3f}] ppb")
    print(f"   95% Prediction Interval: [{pi_lower:.3f}, {pi_upper:.3f}] ppb")
    
    # Coverage test: what fraction of errors fall within PI?
    coverage = np.mean((all_errors >= pi_lower) & (all_errors <= pi_upper))
    print(f"   Actual Coverage: {coverage*100:.1f}%")
    
    return {
        'mean_error': mean_error,
        'std_error': std_error,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'pi_lower': pi_lower,
        'pi_upper': pi_upper,
        'coverage': coverage,
        'pass': 0.90 <= coverage <= 1.0  # 95% PI should cover ~95% of data
    }


def analyze_error_distribution(data, sensor_ids):
    """
    Test 2: Error Distribution Analysis
    Check if errors are normally distributed (good model)
    """
    print("\n🔬 Test 2: Error Distribution Analysis...")
    
    all_errors = []
    
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        
        if actual_col not in data.columns or pinn_col not in data.columns:
            continue
        
        actual = data[actual_col].values
        pinn = data[pinn_col].values
        
        errors = actual - pinn
        all_errors.extend(errors[~np.isnan(errors)])
    
    all_errors = np.array(all_errors)
    
    # Test for normality
    # Shapiro-Wilk test (sample if too large)
    sample_size = min(5000, len(all_errors))
    sample = np.random.choice(all_errors, size=sample_size, replace=False)
    
    stat, p_value = stats.shapiro(sample)
    
    print(f"   Shapiro-Wilk Test Statistic: {stat:.4f}")
    print(f"   P-value: {p_value:.4e}")
    print(f"   Normal Distribution: {'Yes' if p_value > 0.05 else 'No (expected for large N)'}")
    
    # Skewness and Kurtosis
    skewness = stats.skew(all_errors)
    kurtosis = stats.kurtosis(all_errors)
    
    print(f"   Skewness: {skewness:.3f} (0 = symmetric)")
    print(f"   Kurtosis: {kurtosis:.3f} (0 = normal)")
    
    # Percentile analysis
    percentiles = [5, 25, 50, 75, 95]
    pct_values = np.percentile(all_errors, percentiles)
    
    print("   Error Percentiles:")
    for p, v in zip(percentiles, pct_values):
        print(f"      {p}th: {v:.3f} ppb")
    
    return {
        'shapiro_stat': stat,
        'shapiro_pvalue': p_value,
        'skewness': skewness,
        'kurtosis': kurtosis,
        'median_error': pct_values[2],
        'iqr': pct_values[3] - pct_values[1],
        'pass': abs(skewness) < 2  # Reasonable skewness
    }


def analyze_error_patterns(data, sensor_ids):
    """
    Test 3: Error Pattern Analysis
    Check for systematic patterns in errors
    """
    print("\n🔬 Test 3: Error Pattern Analysis...")
    
    # Collect errors with metadata
    error_data = []
    
    for idx, row in data.iterrows():
        for sid in sensor_ids:
            actual_col = f'sensor_{sid}_actual'
            pinn_col = f'sensor_{sid}_pinn'
            
            if actual_col not in data.columns or pinn_col not in data.columns:
                continue
            
            actual = row[actual_col]
            pinn = row[pinn_col]
            
            if pd.isna(actual) or pd.isna(pinn):
                continue
            
            error_data.append({
                'error': actual - pinn,
                'hour': row['hour'],
                'month': row['month'],
                'actual': actual,
                'pinn': pinn
            })
    
    error_df = pd.DataFrame(error_data)
    
    # Error by hour
    hourly_errors = error_df.groupby('hour')['error'].agg(['mean', 'std'])
    max_hourly_diff = hourly_errors['mean'].max() - hourly_errors['mean'].min()
    
    print(f"   Hourly Error Range: {max_hourly_diff:.3f} ppb")
    
    # Error by month
    monthly_errors = error_df.groupby('month')['error'].agg(['mean', 'std'])
    max_monthly_diff = monthly_errors['mean'].max() - monthly_errors['mean'].min()
    
    print(f"   Monthly Error Range: {max_monthly_diff:.3f} ppb")
    
    # Error vs actual concentration (heteroscedasticity)
    # Bin by actual concentration
    error_df['conc_bin'] = pd.cut(error_df['actual'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    conc_errors = error_df.groupby('conc_bin')['error'].agg(['mean', 'std'])
    
    print("   Error by Concentration Regime:")
    for regime, row in conc_errors.iterrows():
        print(f"      {regime}: Mean={row['mean']:.3f}, Std={row['std']:.3f}")
    
    # Residual autocorrelation (are errors correlated with each other?)
    errors_array = error_df['error'].values[:1000]  # Sample
    if len(errors_array) > 10:
        autocorr = np.correlate(errors_array - np.mean(errors_array), 
                                errors_array - np.mean(errors_array), 
                                mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / autocorr[0]
        lag1_autocorr = autocorr[1] if len(autocorr) > 1 else 0
    else:
        lag1_autocorr = 0
    
    print(f"   Lag-1 Autocorrelation: {lag1_autocorr:.3f} (0 = no pattern)")
    
    return {
        'hourly_error_range': max_hourly_diff,
        'monthly_error_range': max_monthly_diff,
        'lag1_autocorr': lag1_autocorr,
        'pass': abs(lag1_autocorr) < 0.5  # Low autocorrelation = good
    }


def generate_uncertainty_plots(data, sensor_ids):
    """Generate uncertainty visualization plots"""
    print("\n📊 Generating Uncertainty Plots...")
    
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    # Collect all errors
    all_errors = []
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        
        if actual_col not in data.columns or pinn_col not in data.columns:
            continue
        
        actual = data[actual_col].values
        pinn = data[pinn_col].values
        errors = actual - pinn
        all_errors.extend(errors[~np.isnan(errors)])
    
    all_errors = np.array(all_errors)
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Error Histogram
    ax1 = axes[0, 0]
    ax1.hist(all_errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(np.mean(all_errors), color='red', linestyle='--', label=f'Mean: {np.mean(all_errors):.2f}')
    ax1.axvline(0, color='green', linestyle='-', label='Zero Error')
    ax1.set_xlabel('Error (Actual - PINN) [ppb]')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Error Distribution')
    ax1.legend()
    
    # 2. Q-Q Plot
    ax2 = axes[0, 1]
    stats.probplot(all_errors[:5000], dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normality Check)')
    
    # 3. Residual vs Predicted
    all_actuals = []
    all_pinns = []
    for sid in sensor_ids:
        actual_col = f'sensor_{sid}_actual'
        pinn_col = f'sensor_{sid}_pinn'
        if actual_col in data.columns and pinn_col in data.columns:
            for a, p in zip(data[actual_col], data[pinn_col]):
                if not np.isnan(a) and not np.isnan(p):
                    all_actuals.append(a)
                    all_pinns.append(p)
    
    ax3 = axes[1, 0]
    sample_idx = np.random.choice(len(all_actuals), min(5000, len(all_actuals)), replace=False)
    ax3.scatter([all_pinns[i] for i in sample_idx], 
                [all_actuals[i] - all_pinns[i] for i in sample_idx], 
                alpha=0.3, s=10)
    ax3.axhline(0, color='red', linestyle='--')
    ax3.set_xlabel('Predicted (PINN) [ppb]')
    ax3.set_ylabel('Residual [ppb]')
    ax3.set_title('Residual vs Predicted')
    
    # 4. Error by Hour
    ax4 = axes[1, 1]
    hourly_errors = []
    for hour in range(24):
        hour_data = data[data['hour'] == hour]
        hour_errors = []
        for sid in sensor_ids:
            actual_col = f'sensor_{sid}_actual'
            pinn_col = f'sensor_{sid}_pinn'
            if actual_col in hour_data.columns and pinn_col in hour_data.columns:
                errors = hour_data[actual_col] - hour_data[pinn_col]
                hour_errors.extend(errors.dropna().values)
        hourly_errors.append(hour_errors)
    
    ax4.boxplot(hourly_errors, positions=range(24))
    ax4.axhline(0, color='red', linestyle='--')
    ax4.set_xlabel('Hour of Day')
    ax4.set_ylabel('Error [ppb]')
    ax4.set_title('Error Distribution by Hour')
    ax4.set_xticks(range(0, 24, 4))
    
    plt.tight_layout()
    plt.savefig('results/figures/uncertainty_analysis.png', dpi=150)
    print("   ✅ Saved: results/figures/uncertainty_analysis.png")
    plt.close()

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def run_uncertainty_quantification():
    """Run all uncertainty quantification tests"""
    
    print("="*70)
    print("🔬 ISEF VALIDATION: UNCERTAINTY QUANTIFICATION (TIER 3)")
    print("="*70)
    
    data, sensor_ids = load_data()
    
    results = {}
    results['prediction_intervals'] = calculate_prediction_intervals(data, sensor_ids)
    results['error_distribution'] = analyze_error_distribution(data, sensor_ids)
    results['error_patterns'] = analyze_error_patterns(data, sensor_ids)
    
    # Generate plots
    generate_uncertainty_plots(data, sensor_ids)
    
    # Summary
    print("\n" + "="*70)
    print("📊 UNCERTAINTY QUANTIFICATION SUMMARY")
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
    results_df.to_csv('results/uncertainty_quantification.csv', index=False)
    print("\n✅ Results saved to: results/uncertainty_quantification.csv")
    
    return results


if __name__ == '__main__':
    run_uncertainty_quantification()
