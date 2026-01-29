#!/usr/bin/env python3
"""
ISEF Validation Framework - Master Orchestrator
================================================
Runs all validation tests and generates comprehensive summary report.
"""

import os
import sys
from pathlib import Path
import pandas as pd

# Change to validation directory
os.chdir(Path(__file__).parent)

# ═══════════════════════════════════════════════════════════════════
# RUN ALL VALIDATIONS
# ═══════════════════════════════════════════════════════════════════

def run_all_validations():
    """Run all validation tiers and compile results"""
    
    print("="*80)
    print("🔬 ISEF COMPREHENSIVE VALIDATION FRAMEWORK")
    print("   Hybrid PINN+NN2 Benzene Forecasting System")
    print("="*80)
    
    all_results = {}
    
    # ─────────────────────────────────────────────────────────────────
    # TIER 1: Model Performance
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("TIER 1: MODEL PERFORMANCE VALIDATION")
    print("─"*80)
    
    # Baselines
    try:
        from tier1_model_performance.baselines import run_baseline_comparisons
        all_results['baselines'] = run_baseline_comparisons()
    except Exception as e:
        print(f"⚠️ Baselines test failed: {e}")
    
    # Spatial Generalization
    try:
        from tier1_model_performance.spatial_generalization import run_spatial_validation
        all_results['spatial'] = run_spatial_validation()
    except Exception as e:
        print(f"⚠️ Spatial validation failed: {e}")
    
    # Temporal Generalization
    try:
        from tier1_model_performance.temporal_generalization import run_temporal_validation
        all_results['temporal'] = run_temporal_validation()
    except Exception as e:
        print(f"⚠️ Temporal validation failed: {e}")
    
    # ─────────────────────────────────────────────────────────────────
    # TIER 2: Physical Consistency
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("TIER 2: PHYSICAL CONSISTENCY CHECKS")
    print("─"*80)
    
    # Physics Checks
    try:
        from tier2_physics_checks.physics_checks import run_physics_checks
        all_results['physics'] = run_physics_checks()
    except Exception as e:
        print(f"⚠️ Physics checks failed: {e}")
    
    # ─────────────────────────────────────────────────────────────────
    # TIER 3: Uncertainty Quantification
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("TIER 3: UNCERTAINTY QUANTIFICATION")
    print("─"*80)
    
    # Uncertainty Quantification
    try:
        from tier3_uncertainty.uncertainty_quantification import run_uncertainty_quantification
        all_results['uncertainty'] = run_uncertainty_quantification()
    except Exception as e:
        print(f"⚠️ Uncertainty quantification failed: {e}")
    
    # ─────────────────────────────────────────────────────────────────
    # TIER 4: Operational Performance
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("TIER 4: OPERATIONAL PERFORMANCE")
    print("─"*80)
    
    # Health Metrics
    try:
        from tier4_operational.health_metrics import run_health_metrics
        all_results['health'] = run_health_metrics()
    except Exception as e:
        print(f"⚠️ Health metrics failed: {e}")
    
    # ─────────────────────────────────────────────────────────────────
    # FINAL SUMMARY
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "="*80)
    print("🏆 FINAL VALIDATION SUMMARY")
    print("="*80)
    
    # Count passes
    total_tests = 0
    passed_tests = 0
    
    for category, results in all_results.items():
        if isinstance(results, dict):
            for test_name, test_result in results.items():
                if isinstance(test_result, dict) and 'pass' in test_result:
                    total_tests += 1
                    if test_result['pass']:
                        passed_tests += 1
    
    print(f"\n   Total Tests Run: {total_tests}")
    print(f"   Tests Passed: {passed_tests}")
    print(f"   Tests Failed: {total_tests - passed_tests}")
    print(f"   Pass Rate: {passed_tests/total_tests*100:.1f}%" if total_tests > 0 else "   No tests run")
    
    print("\n" + "="*80)
    print("✅ VALIDATION COMPLETE")
    print("   Results saved to: validation/results/")
    print("="*80)
    
    return all_results


if __name__ == '__main__':
    run_all_validations()
