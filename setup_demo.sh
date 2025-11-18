#!/bin/bash
# Setup script for PMM Demo Package

echo "=================================="
echo "PMM Demo Setup"
echo "=================================="

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip3 install torch torchvision scikit-learn pandas matplotlib plotly flask flask-socketio psutil

# Check if data exists
if [ ! -d "6. Turbofan Engine Degradation Simulation Data Set-CMAPSSData" ]; then
    echo "❌ Turbofan data not found!"
    echo "Please download from NASA CMAPSS dataset"
else
    echo "✅ Turbofan data found"
fi

# Create results directories
mkdir -p turbofan_results
mkdir -p edge_deployment

echo ""
echo "=================================="
echo "✅ Setup Complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Train on turbofan data:"
echo "   python3 train_turbofan_demo.py"
echo ""
echo "2. Deploy to edge devices:"
echo "   python3 deploy_edge_device.py"
echo ""
echo "3. Launch web dashboard:"
echo "   python3 web_dashboard.py --simulate"
echo "   Then open: http://localhost:5000"
echo ""
echo "4. View pitch deck:"
echo "   open pitch_deck_template.md"
echo ""
