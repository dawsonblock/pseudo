
import torch

# Load TorchScript model
model = torch.jit.load('pmm_production.pt')
model.eval()

# Inference function
def predict(input_data):
    with torch.no_grad():
        output = model(input_data)
    return output

# Example usage
if __name__ == "__main__":
    test_input = torch.randn(1, 128)
    result = predict(test_input)
    print(f"Input: {test_input.shape}")
    print(f"Output: {result.shape}")
