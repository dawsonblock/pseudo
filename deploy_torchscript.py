#!/usr/bin/env python3
"""
TorchScript Deployment Script
Exports trained PMM to TorchScript for C++ deployment
"""

import torch
import sys
sys.path.insert(0, '/Users/dawsonblock/Pseudo memory')
exec(open('ppm-new').read().split('if __name__')[0])


def train_and_export_model(
    latent_dim=128,
    max_modes=64,
    training_steps=100,
    export_path='pmm_model.pt'
):
    """Train a PMM and export to TorchScript"""
    
    print("=" * 80)
    print("TORCHSCRIPT DEPLOYMENT PIPELINE")
    print("=" * 80)
    
    # 1. Create and train model
    print("\n1. Creating and training model...")
    pmm = StaticPseudoModeMemory(
        latent_dim=latent_dim,
        max_modes=max_modes,
        init_modes=8
    )
    
    optimizer = torch.optim.Adam(pmm.parameters(), lr=1e-3)
    
    # Synthetic training data (replace with your data)
    train_data = torch.randn(500, latent_dim)
    
    pmm.train()
    for step in range(training_steps):
        # Mini-batch
        batch = train_data[torch.randint(0, len(train_data), (32,))]
        
        recon, comps = pmm(batch, update_memory=True, return_components=True)
        loss = torch.nn.functional.mse_loss(recon, batch)
        loss += 0.1 * comps.get('sparsity_loss', torch.tensor(0.0))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 10 == 0:
            pmm.apply_explicit_updates()
        
        if step % 20 == 0:
            print(f"   Step {step:3d}: Loss={loss.item():.4f}, Modes={pmm.n_active_modes}")
    
    print(f"✅ Training complete! Final active modes: {pmm.n_active_modes}")
    
    # 2. Convert to TorchScript
    print("\n2. Converting to TorchScript...")
    scripted_model = to_torchscript(pmm)
    
    # 3. Save model
    print(f"\n3. Saving to {export_path}...")
    scripted_model.save(export_path)
    
    # Get model size
    import os
    size_mb = os.path.getsize(export_path) / (1024 * 1024)
    print(f"✅ Model saved! Size: {size_mb:.2f} MB")
    
    # 4. Test inference
    print("\n4. Testing inference...")
    loaded_model = torch.jit.load(export_path)
    test_input = torch.randn(10, latent_dim)
    
    pmm.eval()
    loaded_model.eval()
    
    with torch.no_grad():
        original_output, _ = pmm(test_input)
        loaded_output = loaded_model(test_input)
    
    error = torch.nn.functional.mse_loss(original_output, loaded_output).item()
    print(f"   Reconstruction error: {error:.8f}")
    print(f"   {'✅ PASSED' if error < 1e-6 else '❌ FAILED'}")
    
    # 5. Generate C++ inference code
    print("\n5. Generating C++ inference example...")
    cpp_code = f"""
// C++ Inference Example
#include <torch/script.h>
#include <iostream>
#include <vector>

int main() {{
    // Load the model
    torch::jit::script::Module model = torch::jit::load("{export_path}");
    model.eval();
    
    // Create input tensor [{latent_dim} dimensions]
    auto options = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor input = torch::randn({{1, {latent_dim}}}, options);
    
    // Run inference
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input);
    
    torch::Tensor output = model.forward(inputs).toTensor();
    
    std::cout << "Input shape: " << input.sizes() << std::endl;
    std::cout << "Output shape: " << output.sizes() << std::endl;
    
    return 0;
}}

// Compile with:
// g++ -std=c++14 inference.cpp -ltorch -ltorch_cpu -o inference
// ./inference
"""
    
    with open('inference_example.cpp', 'w') as f:
        f.write(cpp_code)
    
    print("✅ C++ example saved to inference_example.cpp")
    
    # 6. Generate Python deployment code
    print("\n6. Generating Python deployment example...")
    python_code = f"""
import torch

# Load TorchScript model
model = torch.jit.load('{export_path}')
model.eval()

# Inference function
def predict(input_data):
    with torch.no_grad():
        output = model(input_data)
    return output

# Example usage
if __name__ == "__main__":
    test_input = torch.randn(1, {latent_dim})
    result = predict(test_input)
    print(f"Input: {{test_input.shape}}")
    print(f"Output: {{result.shape}}")
"""
    
    with open('inference_example.py', 'w') as f:
        f.write(python_code)
    
    print("✅ Python example saved to inference_example.py")
    
    print("\n" + "=" * 80)
    print("DEPLOYMENT COMPLETE!")
    print("=" * 80)
    print(f"""
Files created:
1. {export_path}           - TorchScript model (production ready)
2. inference_example.cpp    - C++ inference code
3. inference_example.py     - Python inference code

Next steps:
1. Test: python3 inference_example.py
2. Deploy to C++ server
3. Deploy to mobile app
4. Integrate into your pipeline
""")
    
    return pmm, scripted_model


if __name__ == "__main__":
    # Run deployment pipeline
    model, scripted = train_and_export_model(
        latent_dim=128,
        max_modes=64,
        training_steps=100,
        export_path='pmm_production.pt'
    )
    
    print("\n🚀 Ready for production deployment!")
