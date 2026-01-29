# NN2 Retraining Guide: 3-Hour Forecast Error Correction

## Overview

NN2 must be **completely retrained** to learn forecast errors instead of instantaneous errors.

## Why Retraining is Required

### Old NN2 (Incorrect)
- **Input**: Conditions at time T
- **PINN Prediction**: Concentration at time T (nowcast)
- **Actual**: Sensor measurement at time T
- **Learned**: Instantaneous prediction errors

### New NN2 (Correct)
- **Input**: Conditions at time T
- **PINN Prediction**: Concentration forecast for time T+3
- **Actual**: Sensor measurement at time T+3
- **Learns**: 3-hour forecast errors

## Data Files Ready for Retraining

✅ `sensors_pinn_benzene_ppb_forecast.csv` - PINN 3-hour forecasts in ppb  
✅ `sensors_final_synced.csv` - Actual sensor measurements  
✅ Meteorology files in `synced/` directory

## Key Changes for NN2 Training Script

### 1. Update Data Loading

**Old (model.py):**
```python
pinn_df = pd.read_csv('sensors_pinn_benzene_ppb.csv')
```

**New:**
```python
pinn_df = pd.read_csv('sensors_pinn_benzene_ppb_forecast.csv')
```

### 2. Update Timestamp Alignment

**Old:**
```python
# Direct merge on timestamp
merged = pd.merge(sensor_df, pinn_df, on='timestamp')
```

**New:**
```python
# PINN timestamps already at T+3, direct merge is correct
# PINN forecast time matches actual measurement time
merged = pd.merge(sensor_df, pinn_df, 
                 left_on='timestamp',  # Actual measurement time
                 right_on='t',          # PINN forecast time (already T+3)
                 how='inner')
```

### 3. Verify Time Alignment

Add this check to your training script:

```python
print("Verifying forecast alignment:")
print(f"PINN forecast range: {pinn_df['t'].min()} to {pinn_df['t'].max()}")
print(f"Sensor data range: {sensor_df['timestamp'].min()} to {sensor_df['timestamp'].max()}")
print(f"Merged samples: {len(merged)}")

# Sample check
sample = merged.iloc[0]
print(f"\nExample alignment:")
print(f"  Sensor measurement time: {sample['timestamp']}")
print(f"  PINN forecast time: {sample['t']}")
print(f"  Should be equal: {sample['timestamp'] == sample['t']}")
```

## Expected Changes in NN2 Performance

### Baseline Error (PINN alone)
- **Forecast MAE** will be **higher** than old nowcast MAE
- Forecasting is inherently harder than nowcasting
- This is expected and correct

### NN2 Improvement
- **Relative improvement** should be **larger** for forecasts
- Forecast errors have more systematic patterns to learn
- Temporal/meteorological correlations stronger at 3-hour lag

## Training Data Statistics

From the generated files:

**PINN Forecast Data:**
- Timestamps: 7,419 (from 2019-01-01 03:00 to 2020-01-01 02:00)
- Sensors: 9
- Format: Wide (one row per timestamp, one column per sensor)

**Matched Training Samples:**
- After merging with actual sensors: ~5,784 timestamps
- Data loss: ~1,635 timestamps (22%)
  - First 3 hours of year (no forecast validation)
  - Missing sensor data periods

**Concentration Ranges (Benzene ppb):**
- Sensor 482010026: 0-16 ppb (mean: 4.7)
- Sensor 482010057: 0-23 ppb (mean: 10.1)
- Sensor 482010069: 0-23 ppb (mean: 12.2)
- Sensor 482010617: 0-10 ppb (mean: 2.7)
- Sensor 482010803: 0-19 ppb (mean: 6.7)
- Sensor 482011015: 0-16 ppb (mean: 4.3)
- Sensor 482011035: 0-26 ppb (mean: 11.6)
- Sensor 482011039: 0-58 ppb (mean: 16.2)
- Sensor 482016000: 2-20 ppb (mean: 11.6)

## Retraining Checklist

### In Colab/Training Environment

- [ ] Upload `sensors_pinn_benzene_ppb_forecast.csv`
- [ ] Upload `sensors_final_synced.csv`
- [ ] Upload meteorology files (or use existing)
- [ ] Update `model.py` data loading paths
- [ ] Verify timestamp alignment (run check code above)
- [ ] Train master NN2 model (all 9 sensors)
- [ ] Train leave-one-out models (9 folds)
- [ ] Download trained models

### Expected Output Files

- `nn2_master_model_forecast.pth` - Master model for all sensors
- `model_fold_0_forecast.pth` through `model_fold_8_forecast.pth` - Cross-validation
- `leave_one_out_results_forecast.json` - Performance metrics

### Validation Metrics to Check

Compare old (nowcast) vs new (forecast) NN2:

| Metric | Old NN2 (Nowcast) | New NN2 (Forecast) | Notes |
|--------|-------------------|-------------------|-------|
| Baseline PINN MAE | ~0.48 ppb | Higher (expected) | Forecast harder |
| NN2 Corrected MAE | ~0.16 ppb | TBD | Should still improve |
| Relative Improvement | 65% | TBD | May be larger |

## After Retraining

### Update Visualization

```python
# In visualize_three_scenarios.py
CONFIG = {
    'pinn_file_calibrated': 'sensors_pinn_benzene_ppb_forecast.csv',
    'nn2_model': 'nn2_results_package/nn2_master_model_forecast.pth',
    # ...
}
```

### Update Apply Script

```python
# In apply_nn2_full_domain.py
pinn_df = pd.read_csv('sensors_pinn_benzene_ppb_forecast.csv')
```

### Update Labels

All visualizations should show:
- "3-Hour Forecast" or "Forecast from T → T+3"
- "Forecast made at 13:00 for 16:00"

## Quick Start Command

```bash
# In Colab, after uploading forecast data files:
python model.py --mode train --data sensors_pinn_benzene_ppb_forecast.csv
```

## Troubleshooting

### Issue: "No matching timestamps"
**Cause**: Timestamp column names don't match  
**Fix**: Check column names in both files, use `left_on`/`right_on` in merge

### Issue: "MAE is very high"
**Cause**: Forecast errors are larger than nowcast (expected)  
**Fix**: This is normal - focus on relative improvement from NN2

### Issue: "Negative correlations"
**Cause**: Possible timestamp misalignment  
**Fix**: Verify PINN forecast time = Sensor measurement time

## Summary

✅ Forecast data files generated  
✅ Timestamps properly aligned (T+3)  
✅ Ready for NN2 retraining  
⏳ Upload to Colab and retrain  
⏳ Download new models  
⏳ Update visualization and apply scripts
