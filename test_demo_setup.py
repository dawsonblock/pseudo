#!/usr/bin/env python3
"""Quick test to verify demo setup is working."""

import sys
sys.path.insert(0, '/Users/dawsonblock/Pseudo memory')

print("Testing demo setup...")
print()

# Test 1: Imports
print("1. Testing imports...")
try:
    from ppm_new import ConsolidatedPMM, UncertaintyPMM
    import pandas as pd
    import torch
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    print("   ✅ All imports successful")
except Exception as e:
    print(f"   ❌ Import error: {e}")
    sys.exit(1)

# Test 2: Data loading
print("2. Testing data loading...")
try:
    from pathlib import Path
    data_dir = Path('/Users/dawsonblock/Pseudo memory/6. Turbofan Engine Degradation Simulation Data Set-CMAPSSData')
    train_file = data_dir / 'train_FD001.txt'
    
    # Load small sample
    df = pd.read_csv(train_file, sep=r'\s+', header=None, nrows=100)
    print(f"   ✅ Loaded {len(df)} samples")
    print(f"   ✅ Shape: {df.shape}")
except Exception as e:
    print(f"   ❌ Data loading error: {e}")
    sys.exit(1)

# Test 3: Model creation
print("3. Testing model creation...")
try:
    model = ConsolidatedPMM(latent_dim=21, max_modes=32)
    print(f"   ✅ ConsolidatedPMM created")
    
    # Test forward pass
    x = torch.randn(5, 21)
    output, _ = model(x, return_components=True)
    print(f"   ✅ Forward pass works: input {x.shape} -> output {output.shape}")
except Exception as e:
    print(f"   ❌ Model error: {e}")
    sys.exit(1)

# Test 4: Uncertainty model
print("4. Testing uncertainty model...")
try:
    umodel = UncertaintyPMM(latent_dim=21, estimate_uncertainty=True)
    output, comps = umodel.forward_with_uncertainty(x, return_components=True)
    print(f"   ✅ UncertaintyPMM works")
    print(f"   ✅ Uncertainty: {comps['total_uncertainty'].mean().item():.3f}")
except Exception as e:
    print(f"   ❌ Uncertainty model error: {e}")
    sys.exit(1)

# Test 5: Basic training step
print("5. Testing training step...")
try:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.MSELoss()
    
    # One training step
    optimizer.zero_grad()
    output, _ = model(x)
    loss = loss_fn(output, x)
    loss.backward()
    optimizer.step()
    
    print(f"   ✅ Training step works: loss = {loss.item():.4f}")
except Exception as e:
    print(f"   ❌ Training error: {e}")
    sys.exit(1)

# Test 6: Plotting
print("6. Testing plotting...")
try:
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.plot([1, 2, 3], [1, 4, 2])
    ax.set_title("Test Plot")
    plt.savefig('/tmp/test_plot.png')
    plt.close()
    print(f"   ✅ Plotting works")
except Exception as e:
    print(f"   ❌ Plotting error: {e}")
    sys.exit(1)

print()
print("="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print()
print("You're ready to run:")
print("  1. python3 train_turbofan_demo.py")
print("  2. python3 web_dashboard.py --simulate")
print()
