#!/usr/bin/env python3
"""
Load and use the trained PMM turbofan model
============================================
"""

import torch
import numpy as np
from pathlib import Path

# Import PMM
import sys
sys.path.insert(0, '/Users/dawsonblock/Pseudo memory')
from ppm_new import ConsolidatedPMM, UncertaintyPMM

print("="*80)
print("LOADING TRAINED PMM MODEL")
print("="*80)

# Load the trained model
model_path = Path('/Users/dawsonblock/Pseudo memory/turbofan_results/pmm_turbofan.pt')

if not model_path.exists():
    print(f"❌ Model not found: {model_path}")
    print("Please run train_turbofan_demo.py first!")
    exit(1)

print(f"\nLoading model from: {model_path}")

# Create model architecture
pmm = ConsolidatedPMM(
    latent_dim=21,
    max_modes=64,
    consolidation_buffer_size=2000,
    importance_decay=0.999
)

# Load trained weights
state_dict = torch.load(model_path, map_location='cpu')
pmm.load_state_dict(state_dict)
pmm.eval()

print("✅ Model loaded successfully!")

# Display model info
print(f"\n📊 MODEL INFO:")
print(f"   Latent dimension: {pmm.latent_dim}")
print(f"   Max modes: {pmm.max_modes}")
print(f"   Active modes: {pmm.n_active_modes}")
print(f"   Total parameters: {sum(p.numel() for p in pmm.parameters()):,}")

# Test with random sensor data
print(f"\n🧪 TEST INFERENCE:")
print("   Generating random sensor reading (21 sensors)...")

test_input = torch.randn(1, 21)  # 1 sample, 21 sensors

with torch.no_grad():
    reconstruction, components = pmm(test_input, return_components=True)
    
    # Calculate reconstruction error
    mse = torch.nn.functional.mse_loss(reconstruction, test_input).item()
    
print(f"   ✅ Inference successful!")
print(f"   Reconstruction MSE: {mse:.6f}")
print(f"   Active modes used: {components.get('n_active', 'N/A')}")

# Show how to use for prediction
print(f"\n💡 USAGE EXAMPLES:")
print(f"\n1. BASIC PREDICTION:")
print("""
import torch
from ppm_new import ConsolidatedPMM

# Load model
pmm = ConsolidatedPMM(latent_dim=21, max_modes=64)
pmm.load_state_dict(torch.load('turbofan_results/pmm_turbofan.pt'))
pmm.eval()

# Make prediction
sensor_data = torch.FloatTensor([[...21 sensor values...]])
reconstruction, _ = pmm(sensor_data)

# Check for anomalies
error = torch.nn.functional.mse_loss(reconstruction, sensor_data).item()
is_anomaly = error > threshold  # Define your threshold
""")

print(f"\n2. WITH UNCERTAINTY:")
print("""
from ppm_new import UncertaintyPMM

# Create uncertainty model
upmm = UncertaintyPMM(latent_dim=21, estimate_uncertainty=True)
upmm.load_state_dict(torch.load('turbofan_results/pmm_turbofan.pt'), strict=False)
upmm.eval()

# Get prediction with uncertainty
sensor_data = torch.FloatTensor([[...21 sensor values...]])
reconstruction, components = upmm.forward_with_uncertainty(
    sensor_data,
    return_components=True
)

uncertainty = components['total_uncertainty'].mean().item()
print(f"Uncertainty: {uncertainty:.3f}")

# Flag high uncertainty for review
if uncertainty > 0.7:
    print("⚠️ HIGH UNCERTAINTY - Manual inspection recommended")
""")

print(f"\n3. BATCH PROCESSING:")
print("""
# Process multiple samples
batch_data = torch.FloatTensor([
    [...21 sensors...],  # Engine 1
    [...21 sensors...],  # Engine 2
    [...21 sensors...],  # Engine 3
])

with torch.no_grad():
    reconstructions, _ = pmm(batch_data)
    
# Get errors for each
errors = torch.nn.functional.mse_loss(
    reconstructions, batch_data, reduction='none'
).mean(dim=1)

for i, error in enumerate(errors):
    print(f"Engine {i+1}: Error = {error.item():.4f}")
""")

print(f"\n4. EXPORT FOR DEPLOYMENT:")
print("""
# Export to TorchScript for production
pmm.eval()
example_input = torch.randn(1, 21)
traced_model = torch.jit.trace(pmm, example_input)
traced_model.save('pmm_production.pt')

# Load in C++ or production Python
production_model = torch.jit.load('pmm_production.pt')
""")

print(f"\n📁 FILES AVAILABLE:")
print(f"   - pmm_turbofan.pt           (Trained model)")
print(f"   - continual_learning.png    (Zero forgetting proof)")
print(f"   - uncertainty_analysis.png  (Failure predictions)")
print(f"   - mode_structure.png        (Architecture viz)")
print(f"   - demo_report.txt           (Full summary)")
print(f"   - training_metrics.json     (Detailed metrics)")

print(f"\n🚀 NEXT STEPS:")
print(f"   1. Use in dashboard: python3 web_dashboard.py --model turbofan_results/pmm_turbofan.pt")
print(f"   2. Deploy to edge: python3 deploy_edge_device.py")
print(f"   3. Integrate into your application")
print(f"   4. Present results to customers/investors")

print(f"\n" + "="*80)
print(f"✅ MODEL READY FOR DEPLOYMENT!")
print(f"="*80)
