#!/usr/bin/env python3
"""
Validate PMM Model Accuracy on Turbofan Test Data
==================================================
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# Import PMM
import sys
sys.path.insert(0, '/Users/dawsonblock/Pseudo memory')
from ppm_new import ConsolidatedPMM, UncertaintyPMM

print("="*80)
print("VALIDATING PMM MODEL ACCURACY")
print("="*80)

# Load the trained model
model_path = Path('turbofan_results/pmm_turbofan.pt')
pmm = ConsolidatedPMM(latent_dim=21, max_modes=64)
pmm.load_state_dict(torch.load(model_path, map_location='cpu'))
pmm.eval()

print("\n✅ Model loaded")

# Load test data
data_dir = Path('6. Turbofan Engine Degradation Simulation Data Set-CMAPSSData')
test_file = data_dir / 'test_FD001.txt'
rul_file = data_dir / 'RUL_FD001.txt'

# Column names
sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
index_cols = ['unit_id', 'time_cycle']
setting_cols = ['setting_1', 'setting_2', 'setting_3']
all_cols = index_cols + setting_cols + sensor_cols

# Load test data
test_df = pd.read_csv(test_file, sep=r'\s+', header=None, names=all_cols)
rul_df = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['RUL'])

print(f"✅ Loaded {len(test_df)} test samples from {test_df['unit_id'].nunique()} engines")

# Scale data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(test_df[sensor_cols].values)

print("\n" + "="*80)
print("ACCURACY METRICS")
print("="*80)

# Calculate reconstruction errors for each sample
reconstruction_errors = []
uncertainties = []

print("\nProcessing test samples...")
with torch.no_grad():
    for i in range(0, len(scaled_data), 100):  # Process in batches
        batch = torch.FloatTensor(scaled_data[i:i+100])
        recon, comps = pmm(batch, return_components=True)
        
        # Calculate errors
        errors = torch.nn.functional.mse_loss(
            recon, batch, reduction='none'
        ).mean(dim=1).numpy()
        
        reconstruction_errors.extend(errors)

reconstruction_errors = np.array(reconstruction_errors)

print(f"✅ Processed {len(reconstruction_errors)} samples")

# Calculate statistics
print(f"\n📊 RECONSTRUCTION ERROR STATISTICS:")
print(f"   Mean:   {reconstruction_errors.mean():.6f}")
print(f"   Median: {np.median(reconstruction_errors):.6f}")
print(f"   Std:    {reconstruction_errors.std():.6f}")
print(f"   Min:    {reconstruction_errors.min():.6f}")
print(f"   Max:    {reconstruction_errors.max():.6f}")

# Analyze per engine
print(f"\n📊 PER-ENGINE ANALYSIS:")
engine_stats = []

for engine_id in test_df['unit_id'].unique()[:10]:  # First 10 engines
    engine_mask = test_df['unit_id'] == engine_id
    engine_errors = reconstruction_errors[engine_mask]
    
    # Get true RUL for this engine (last cycle)
    true_rul = rul_df.iloc[engine_id - 1]['RUL']
    avg_error = engine_errors.mean()
    
    # High error suggests impending failure
    risk_level = "HIGH" if avg_error > reconstruction_errors.mean() else "NORMAL"
    
    engine_stats.append({
        'engine_id': engine_id,
        'avg_error': avg_error,
        'true_rul': true_rul,
        'risk': risk_level
    })
    
    print(f"   Engine {engine_id:3d}: Error={avg_error:.6f}, True RUL={true_rul:3.0f} cycles, Risk={risk_level}")

# Compare high-error engines with low RUL
print(f"\n📊 FAILURE PREDICTION ACCURACY:")

threshold = reconstruction_errors.mean()
rul_threshold = 30  # Engines with RUL < 30 are "at risk"

# Get last sample for each engine (where we have RUL)
last_samples = test_df.groupby('unit_id').tail(1).reset_index(drop=True)
last_errors = []

for i, row in last_samples.iterrows():
    engine_id = int(row['unit_id']) - 1
    error = reconstruction_errors[test_df['unit_id'] == row['unit_id']].mean()
    last_errors.append(error)

last_errors = np.array(last_errors)

# Classification metrics
predicted_risky = last_errors > threshold
actual_risky = rul_df['RUL'].values < rul_threshold

true_positives = np.sum(predicted_risky & actual_risky)
false_positives = np.sum(predicted_risky & ~actual_risky)
true_negatives = np.sum(~predicted_risky & ~actual_risky)
false_negatives = np.sum(~predicted_risky & actual_risky)

precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
accuracy = (true_positives + true_negatives) / len(rul_df)

print(f"   Threshold: Error > {threshold:.6f}")
print(f"   True Positives:  {true_positives:3d} (Correctly flagged risky)")
print(f"   False Positives: {false_positives:3d} (False alarms)")
print(f"   True Negatives:  {true_negatives:3d} (Correctly flagged safe)")
print(f"   False Negatives: {false_negatives:3d} (Missed failures)")
print(f"\n   Accuracy:  {accuracy*100:.1f}%")
print(f"   Precision: {precision*100:.1f}% (of flagged, how many were truly risky)")
print(f"   Recall:    {recall*100:.1f}% (of risky, how many we caught)")

# Visualize
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Error distribution
axes[0, 0].hist(reconstruction_errors, bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].axvline(threshold, color='red', linestyle='--', label=f'Threshold={threshold:.4f}')
axes[0, 0].set_xlabel('Reconstruction Error')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Error Distribution')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Error vs RUL
axes[0, 1].scatter(rul_df['RUL'], last_errors, alpha=0.5)
axes[0, 1].axhline(threshold, color='red', linestyle='--', label='Error threshold')
axes[0, 1].axvline(rul_threshold, color='orange', linestyle='--', label='RUL threshold')
axes[0, 1].set_xlabel('True RUL (cycles)')
axes[0, 1].set_ylabel('Reconstruction Error')
axes[0, 1].set_title('Error vs Remaining Useful Life')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(actual_risky, predicted_risky)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[1, 0], cmap='Blues')
axes[1, 0].set_xlabel('Predicted')
axes[1, 0].set_ylabel('Actual')
axes[1, 0].set_title('Confusion Matrix')
axes[1, 0].set_xticklabels(['Safe', 'Risky'])
axes[1, 0].set_yticklabels(['Safe', 'Risky'])

# 4. Per-engine error timeline (first 5 engines)
for engine_id in range(1, 6):
    engine_mask = test_df['unit_id'] == engine_id
    engine_errors = reconstruction_errors[engine_mask]
    axes[1, 1].plot(engine_errors, label=f'Engine {engine_id}', alpha=0.7)

axes[1, 1].axhline(threshold, color='red', linestyle='--', label='Threshold', linewidth=2)
axes[1, 1].set_xlabel('Time (cycles)')
axes[1, 1].set_ylabel('Reconstruction Error')
axes[1, 1].set_title('Error Over Time (Sample Engines)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('turbofan_results/accuracy_validation.png', dpi=150, bbox_inches='tight')
print(f"\n✅ Validation plot saved: turbofan_results/accuracy_validation.png")

# Summary
print("\n" + "="*80)
print("VALIDATION SUMMARY")
print("="*80)

print(f"\n✅ Model Performance:")
print(f"   - Overall Accuracy: {accuracy*100:.1f}%")
print(f"   - Can detect {recall*100:.1f}% of at-risk engines")
print(f"   - {precision*100:.1f}% of flagged engines are truly at risk")

print(f"\n💡 How to Interpret:")
print(f"   - HIGH reconstruction error = Engine deviating from normal patterns")
print(f"   - Errors above {threshold:.4f} suggest potential failure")
print(f"   - Model learned patterns from 25 training engines")
print(f"   - Testing on 100 different engines (generalization)")

print(f"\n📊 What This Means:")
if accuracy > 0.7:
    print(f"   ✅ GOOD: Model generalizes well to new engines")
if precision > 0.6:
    print(f"   ✅ GOOD: Low false alarm rate")
if recall > 0.6:
    print(f"   ✅ GOOD: Catches most failures before they happen")

print(f"\n🎯 In the Dashboard:")
print(f"   - Watch for errors > {threshold:.4f}")
print(f"   - These engines are predicted to fail soon")
print(f"   - Inspect them manually for maintenance")

print("\n" + "="*80)
print("✅ VALIDATION COMPLETE")
print("="*80)
