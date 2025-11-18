#!/bin/bash
# Start dashboard on port 8080 to avoid conflicts

echo "Starting PMM Dashboard on port 8080..."
echo ""
python3 web_dashboard.py --model turbofan_results/pmm_turbofan.pt --port 8080
