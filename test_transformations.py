#!/usr/bin/env python3
"""
Test various transformations of PINN outputs to find the correct scale
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize

def load_data():
    """Load actual and PINN predictions"""
    actual = pd.read_csv('sensors_final_synced.csv')
    pinn = pd.read_csv('sensors_pinn_superimposed.csv')
    
    actual['t'] = pd.to_datetime(actual['t'])
    pinn['t'] = pd.to_datetime(pinn['t'])
    
    merged = pd.merge(actual, pinn, on='t', how='inner', suffixes=('_actual', '_pinn'))
    return merged


def test_transformation(actual, pinn_raw, transform_fn, name):
    """Test a transformation function"""
    pinn_transformed = transform_fn(pinn_raw)
    
    # Remove NaN and infinite values
    valid_mask = np.isfinite(actual) & np.isfinite(pinn_transformed)
    actual_clean = actual[valid_mask]
    pinn_clean = pinn_transformed[valid_mask]
    
    if len(actual_clean) == 0:
        return None
    
    # Calculate metrics
    correlation = stats.pearsonr(actual_clean, pinn_clean)[0] if len(actual_clean) > 1 else np.nan
    mae = np.mean(np.abs(actual_clean - pinn_clean))
    rmse = np.sqrt(np.mean((actual_clean - pinn_clean)**2))
    
    return {
        'name': name,
        'correlation': correlation,
        'mae': mae,
        'rmse': rmse,
        'mean': np.mean(pinn_clean),
        'std': np.std(pinn_clean),
        'min': np.min(pinn_clean),
        'max': np.max(pinn_clean),
        'n_valid': len(actual_clean)
    }


def main():
    print("Loading data...")
    merged = load_data()
    
    # Pick one sensor for testing
    sensor_id = '482010069'
    actual_col = f'sensor_{sensor_id}_actual'
    pinn_col = f'sensor_{sensor_id}_pinn'
    
    valid = merged[[actual_col, pinn_col]].dropna()
    actual = valid[actual_col].values
    pinn_raw = valid[pinn_col].values
    
    print(f"\nTesting transformations on sensor {sensor_id}")
    print(f"Samples: {len(actual)}")
    print(f"Actual range: [{actual.min():.3f}, {actual.max():.3f}]")
    print(f"PINN raw range: [{pinn_raw.min():.1f}, {pinn_raw.max():.1f}]")
    print("\n" + "="*80)
    
    # Test various transformations
    transformations = [
        ("Raw (no transform)", lambda x: x),
        ("Exponential: exp(x)", lambda x: np.exp(x)),
        ("Exponential: exp(x/100)", lambda x: np.exp(x/100)),
        ("Exponential: exp(x/1000)", lambda x: np.exp(x/1000)),
        ("Shifted exp: exp(x + 2000)", lambda x: np.exp(x + 2000)),
        ("Shifted exp: exp(x + 2100)", lambda x: np.exp(x + 2100)),
        ("Abs value", lambda x: np.abs(x)),
        ("Negative: -x", lambda x: -x),
        ("Scaled: -x/10", lambda x: -x/10),
        ("Scaled: -x/100", lambda x: -x/100),
        ("Inverse: 1/x", lambda x: 1/x),
        ("Square: x^2", lambda x: x**2),
        ("Sqrt abs: sqrt(abs(x))", lambda x: np.sqrt(np.abs(x))),
    ]
    
    results = []
    for name, transform_fn in transformations:
        try:
            result = test_transformation(actual, pinn_raw, transform_fn, name)
            if result:
                results.append(result)
        except Exception as e:
            print(f"Failed {name}: {e}")
    
    # Sort by correlation
    results_df = pd.DataFrame(results).sort_values('correlation', ascending=False)
    
    print("\nTRANSFORMATION RESULTS (sorted by correlation)")
    print("-" * 80)
    for _, row in results_df.head(10).iterrows():
        print(f"\n{row['name']}:")
        print(f"  Correlation: {row['correlation']:.4f}")
        print(f"  MAE: {row['mae']:.3f}")
        print(f"  Output range: [{row['min']:.3e}, {row['max']:.3e}]")
        print(f"  Output mean±std: {row['mean']:.3e} ± {row['std']:.3e}")
    
    print("\n" + "="*80)
    print("BEST TRANSFORMATION:")
    best = results_df.iloc[0]
    print(f"  {best['name']}")
    print(f"  Correlation: {best['correlation']:.4f}")
    print(f"  MAE: {best['mae']:.3f}")
    print("\n" + "="*80)
    
    # Save results
    results_df.to_csv('transformation_tests.csv', index=False)
    print("\nResults saved to transformation_tests.csv")
    
    # Try to find optimal linear scaling
    print("\n" + "="*80)
    print("OPTIMAL LINEAR SCALING")
    print("-" * 80)
    
    # Find best a, b for: actual = a * pinn + b
    A = np.vstack([pinn_raw, np.ones(len(pinn_raw))]).T
    coeffs, residuals, _, _ = np.linalg.lstsq(A, actual, rcond=None)
    a, b = coeffs
    
    predicted = a * pinn_raw + b
    corr = stats.pearsonr(actual, predicted)[0]
    mae = np.mean(np.abs(actual - predicted))
    
    print(f"Best linear fit: actual = {a:.6f} * pinn + {b:.6f}")
    print(f"Correlation: {corr:.4f}")
    print(f"MAE: {mae:.3f}")
    print(f"Output range: [{predicted.min():.3f}, {predicted.max():.3f}]")


if __name__ == '__main__':
    main()
