
// C++ Inference Example
#include <torch/script.h>
#include <iostream>
#include <vector>

int main() {
    // Load the model
    torch::jit::script::Module model = torch::jit::load("pmm_production.pt");
    model.eval();
    
    // Create input tensor [128 dimensions]
    auto options = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor input = torch::randn({1, 128}, options);
    
    // Run inference
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input);
    
    torch::Tensor output = model.forward(inputs).toTensor();
    
    std::cout << "Input shape: " << input.sizes() << std::endl;
    std::cout << "Output shape: " << output.sizes() << std::endl;
    
    return 0;
}

// Compile with:
// g++ -std=c++14 inference.cpp -ltorch -ltorch_cpu -o inference
// ./inference
