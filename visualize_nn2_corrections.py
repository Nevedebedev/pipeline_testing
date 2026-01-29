#!/usr/bin/env python3
"""
Visualize NN2 Correction Fields

Creates visualizations of:
1. Correction field at a single timestamp
2. Sensor locations overlaid
3. Comparison: PINN vs NN2-corrected
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import pandas as pd

def visualize_correction_field(npz_path, timestamp_idx=0):
    """
    Visualize a single correction field
    
    Args:
        npz_path: Path to correction_fields.npz
        timestamp_idx: Which timestamp to visualize
    """
    
    # Load data
    data = np.load(npz_path, allow_pickle=True)
    
    correction_fields = data['correction_fields']
    grid_x = data['grid_x']
    grid_y = data['grid_y']
    sensor_coords = data['sensor_coords']
    timestamps = data['timestamps']
    
    # Get specific timestamp
    correction_field = correction_fields[timestamp_idx]
    timestamp = timestamps[timestamp_idx]
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Correction field
    ax = axes[0]
    
    # Use diverging colormap centered at 0
    vmax = max(abs(correction_field.min()), abs(correction_field.max()))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    
    im = ax.contourf(grid_x, grid_y, correction_field, levels=20, cmap='RdBu_r', norm=norm)
    plt.colorbar(im, ax=ax, label='Correction (ppb)')
    
    # Overlay sensor locations
    sensor_x = [coord[0] for coord in sensor_coords]
    sensor_y = [coord[1] for coord in sensor_coords]
    ax.scatter(sensor_x, sensor_y, c='black', s=100, marker='o', 
               edgecolors='white', linewidths=2, label='Sensors', zorder=10)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'NN2 Correction Field\n{timestamp}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Plot 2: Correction magnitude
    ax = axes[1]
    
    im = ax.contourf(grid_x, grid_y, np.abs(correction_field), levels=20, cmap='YlOrRd')
    plt.colorbar(im, ax=ax, label='|Correction| (ppb)')
    
    ax.scatter(sensor_x, sensor_y, c='black', s=100, marker='o',
               edgecolors='white', linewidths=2, label='Sensors', zorder=10)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Correction Magnitude\n{timestamp}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig('nn2_correction_field_example.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization to nn2_correction_field_example.png")
    plt.show()
    
    # Print statistics
    print(f"\n{'='*60}")
    print(f"CORRECTION FIELD STATISTICS")
    print(f"{'='*60}")
    print(f"Timestamp: {timestamp}")
    print(f"Grid shape: {correction_field.shape}")
    print(f"Mean correction: {correction_field.mean():.4f} ppb")
    print(f"Std correction: {correction_field.std():.4f} ppb")
    print(f"Min correction: {correction_field.min():.4f} ppb")
    print(f"Max correction: {correction_field.max():.4f} ppb")
    print(f"{'='*60}")


if __name__ == '__main__':
    visualize_correction_field('nn2_corrected_domain/correction_fields.npz', timestamp_idx=0)
