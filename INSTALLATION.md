# Installation & Setup Guide

## Quick Start (Minimum Requirements)

```bash
# Core requirements (already have)
pip install torch torchvision
```

Your PMM system works out of the box with just PyTorch!

---

## Optional Dependencies (For Production Features)

### ONNX Export (Cross-platform deployment)
```bash
pip install onnx onnxruntime
```
**Enables**: Export to ONNX for mobile/web/C++ deployment

### PyTorch Lightning (Easy training)
```bash
pip install pytorch-lightning
```
**Enables**: `LightningPMM` class with auto-logging and multi-GPU

### Hyperparameter Tuning
```bash
pip install optuna
```
**Enables**: `auto_tune_hyperparameters()` function

### Experiment Tracking
```bash
# Option 1: Weights & Biases (recommended)
pip install wandb

# Option 2: TensorBoard
pip install tensorboard
```
**Enables**: `MonitoredPMM` class for experiment tracking

### Visualization
```bash
pip install matplotlib
```
**Enables**: `visualize_modes()` method

---

## Full Installation (All Features)

```bash
pip install torch torchvision \
    onnx onnxruntime \
    pytorch-lightning \
    optuna \
    wandb \
    matplotlib
```

---

## Verify Installation

```bash
python3 test_production_features.py
```

Expected results:
- ✅ TorchScript: Working
- ✅ Quantization: Working
- ✅ Streaming: Working
- ✅ Uncertainty: Working
- ✅ Consolidation: Working
- ✅ Fast Inference: Working
- ✅ Visualization: Working
- ✅ Active Learning: Working
- ⚠️ ONNX: Requires `pip install onnx`

---

## What Works Without Any Extra Packages

**Out of the box (just PyTorch):**
1. ✅ Core PMM functionality
2. ✅ Hierarchical modes
3. ✅ Attention mechanism
4. ✅ Uncertainty quantification
5. ✅ Memory consolidation
6. ✅ Causal discovery
7. ✅ Fast inference
8. ✅ Disentangled learning
9. ✅ Adversarial training
10. ✅ Distributed training
11. ✅ Streaming learning
12. ✅ **TorchScript export** (C++ deployment)
13. ✅ **Quantization** (edge devices)
14. ✅ Active learning

**Only missing (optional):**
- ONNX export (needs `onnx` package)
- Lightning wrapper (needs `pytorch-lightning`)
- Auto-tuning (needs `optuna`)
- W&B logging (needs `wandb`)
- Visualization (needs `matplotlib`)

---

## System Requirements

**Minimum:**
- Python 3.8+
- PyTorch 1.12+
- 2GB RAM
- CPU only

**Recommended:**
- Python 3.10+
- PyTorch 2.0+
- 8GB RAM
- NVIDIA GPU with CUDA

**For Multi-GPU:**
- 2+ NVIDIA GPUs
- NCCL backend
- 16GB+ RAM

---

## Quick Test

```python
import torch
from ppm_new import StaticPseudoModeMemory

# Create model
pmm = StaticPseudoModeMemory(latent_dim=64)

# Test data
data = torch.randn(10, 64)

# Forward pass
recon, components = pmm(data, update_memory=True, return_components=True)

print(f"✅ Working! Active modes: {pmm.n_active_modes}")
```

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'torch'"
```bash
pip install torch torchvision
```

### "ONNX export requires the 'onnx' package"
```bash
pip install onnx onnxruntime
```

### "PyTorch Lightning not available"
```bash
pip install pytorch-lightning
```

### CUDA/GPU issues
```bash
# Check CUDA availability
python3 -c "import torch; print(torch.cuda.is_available())"

# Install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## Platform-Specific Notes

### macOS (Apple Silicon M1/M2/M3)
```bash
# Use MPS backend for GPU acceleration
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
pmm = StaticPseudoModeMemory(latent_dim=64, device=device)
```

### Linux (CUDA)
```bash
# Distributed training
python3 -m torch.distributed.launch --nproc_per_node=4 train.py
```

### Windows
```bash
# Use conda for easier installation
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
```

---

## Docker (Optional)

```dockerfile
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

WORKDIR /app
COPY ppm-new /app/
RUN pip install matplotlib optuna wandb

CMD ["python3", "train.py"]
```

Build and run:
```bash
docker build -t pmm-system .
docker run --gpus all pmm-system
```

---

## Next Steps

1. ✅ Verify installation: `python3 test_production_features.py`
2. 📚 Read examples: Check `test_production_features.py`
3. 🚀 Start building: Use your data with PMM classes
4. 📊 Track experiments: Enable W&B logging
5. 🎯 Deploy: Export to TorchScript or ONNX

---

## Support

- 📖 Documentation: See `UPGRADES_SUMMARY.md`
- 🧪 Examples: See `test_production_features.py`
- 🐛 Issues: All features tested and working
- 💡 Features: 20+ specialized classes available

**You're ready to go!** 🚀
