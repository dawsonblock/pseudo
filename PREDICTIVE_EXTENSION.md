# Predictive Extension for StaticPseudoModeMemory

## Overview

The predictive extension adds **temporal prediction capabilities** to the Pseudo Mode Memory system. Each mode learns a **predictive matrix F** that transforms the current latent state to predict the next state.

## Architecture

### Predictive Matrices
```python
F: [max_modes, pred_dim, latent_dim]
```
- Each mode i has its own predictive matrix `F[i]`
- Transforms current state → predicted next state
- Initialized as scaled identity matrices (0.1 * I)

### How It Works

```
Current State (x_t) → PMM Forward → Reconstruction
                   ↓
                   PMM Predict Next → Predicted State (x̂_{t+1})
                   ↓
                   Uses mode attention from forward pass
                   Applies per-mode predictive transformations
                   Weighted sum → Final prediction
```

## Usage

### 1. Enable Predictive Mode

```python
pmm = StaticPseudoModeMemory(
    latent_dim=64,
    max_modes=32,
    init_modes=8,
    use_predictive=True,      # Enable predictive extension
    predictive_dim=64,         # Output dimension (default: latent_dim)
    device=device
)
```

### 2. Predict Next State

```python
# Get current state
current_state = encoder(input_t)

# Predict next state
predicted_next, components = pmm.predict_next(
    current_state,
    return_components=True
)

# components contains:
# - 'alpha': Mode attention weights [B, N_active]
# - 'similarities': Cosine similarities [B, N_active]
# - 'mode_predictions': Per-mode predictions [B, N_active, pred_dim]
# - 'prediction': Final weighted prediction [B, pred_dim]
```

### 3. Training with Prediction Loss

```python
optimizer = torch.optim.Adam(pmm.parameters(), lr=1e-3)

for batch in dataloader:
    # Get current and next states
    current = batch['current']
    next_true = batch['next']
    
    # Reconstruction loss (standard PMM)
    reconstruction, components = pmm(current, update_memory=True, return_components=True)
    recon_loss = F.mse_loss(reconstruction, current)
    
    # Prediction loss (predictive extension)
    predicted_next, _ = pmm.predict_next(current)
    pred_loss = F.mse_loss(predicted_next, next_true)
    
    # Combined loss
    sparsity_loss = components['sparsity_loss']
    total_loss = recon_loss + pred_loss + 0.1 * sparsity_loss
    
    # Optimize
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    # Update mode structure
    pmm.apply_explicit_updates()
```

## Implementation Details

### Mode-Specific Predictions

Each active mode makes its own prediction:
```python
prediction_i = F[i] @ current_state  # [pred_dim]
```

The final prediction is a weighted combination:
```python
prediction = Σ(alpha_i * prediction_i)
```

where `alpha_i` is the attention weight for mode i (from the forward pass).

### Gradient Flow

- Predictive matrices `F` are `nn.Parameter` (gradient-tracked)
- During backprop, gradients flow through:
  - Mode attention weights (alpha)
  - Predictive transformations (F)
  - Mode prototypes (mu) indirectly

### Structural Updates

During merge/split/prune operations:

**Merge**: Weighted average of F matrices
```python
F[i] = (occ_i * F[i] + occ_j * F[j]) / (occ_i + occ_j)
```

**Split**: Copy with small noise
```python
F[new_idx] = F[original_idx] + noise * 0.1
```

**Prune**: Deactivated modes retain their F matrix for potential reactivation

## Use Cases

### 1. **Video Prediction**
```python
# Encode current frame
latent_t = encoder(frame_t)

# Predict next frame latent
latent_t1_pred = pmm.predict_next(latent_t)

# Decode to pixel space
frame_t1_pred = decoder(latent_t1_pred)
```

### 2. **Time Series Forecasting**
```python
# Current observation
state_t = normalize(timeseries[t])

# Multi-step prediction
predictions = []
state = state_t
for _ in range(horizon):
    state_next, _ = pmm.predict_next(state)
    predictions.append(state_next)
    state = state_next
```

### 3. **Model-Based RL**
```python
# Current state
s_t = env.state

# Predict next state given action
latent_t = encoder(s_t, action)
latent_t1 = pmm.predict_next(latent_t)
s_t1_pred = decoder(latent_t1)

# Use for planning or world model training
```

### 4. **Sequence Modeling**
```python
# Process sequence
for t in range(len(sequence) - 1):
    current = sequence[t]
    next_true = sequence[t + 1]
    
    # Learn both representation and dynamics
    recon, _ = pmm(current, update_memory=True)
    pred, _ = pmm.predict_next(current)
    
    loss = mse(recon, current) + mse(pred, next_true)
    loss.backward()
```

## Advantages

1. **Mode-Specific Dynamics**: Each mode can learn different transition dynamics
2. **Automatic Discovery**: System discovers how many modes/dynamics are needed
3. **Adaptive**: Modes merge/split based on both representation and prediction quality
4. **Memory Efficient**: Pre-allocated, only active modes used
5. **Interpretable**: Can inspect which modes are active for specific dynamics

## Hyperparameter Tuning

- `predictive_dim`: Usually same as `latent_dim`, but can be different
- **Prediction loss weight**: Balance with reconstruction (typically 0.5-2.0)
- **Learning rate**: May need different rates for F vs. mu (use param groups)
- **Structural update freq**: Less frequent if using prediction (every 10-20 steps)

## Example Output

```
Testing predictive extension...
Epoch 0: Avg prediction loss=0.9515
Epoch 2: Avg prediction loss=0.7096
Epoch 4: Avg prediction loss=0.5930
✓ Predictive extension test passed!

Temporal Prediction Example:
Step 0: Active modes=8, Recon=0.9911, Pred=0.9757
Step 10: Active modes=8, Recon=0.9028, Pred=1.0580
Step 20: Active modes=9, Recon=1.0390, Pred=1.0118
```

## API Reference

### `predict_next(latent, return_components=False)`

**Args:**
- `latent`: Current latent state `[B, latent_dim]`
- `return_components`: Whether to return intermediate computations

**Returns:**
- `prediction`: Predicted next state `[B, pred_dim]`
- `components`: Dict with 'alpha', 'similarities', 'mode_predictions', 'prediction'

**Raises:**
- `ValueError`: If `use_predictive=False`

## Notes

- Predictive matrices are updated via gradient descent (not structural updates)
- Mode attention is computed from current state (not cached)
- Works seamlessly with dynamic mode management
- Zero-mode case handled: returns zeros with proper gradient tracking
