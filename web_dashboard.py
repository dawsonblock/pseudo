#!/usr/bin/env python3
"""
Real-Time Web Dashboard for PMM Predictions
============================================

Features:
- Live sensor data visualization
- Failure probability gauges
- Historical trend charts
- Uncertainty indicators
- Alert notifications
- Multi-engine monitoring

Tech Stack:
- Flask (web server)
- Plotly (interactive charts)
- Socket.IO (real-time updates)
- Bootstrap (UI)
"""

from flask import Flask, render_template_string, jsonify, request
from flask_socketio import SocketIO, emit
import torch
import numpy as np
import json
from datetime import datetime
from collections import deque
import threading
import time

# Import PMM
import sys
sys.path.insert(0, '/Users/dawsonblock/Pseudo memory')
from ppm_new import UncertaintyPMM

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global state
class DashboardState:
    def __init__(self):
        self.model = None
        self.history = deque(maxlen=1000)
        self.engines = {}
        self.alerts = deque(maxlen=50)
        
state = DashboardState()


# HTML Template (embedded for single-file deployment)
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>PMM Predictive Maintenance Dashboard</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    
    <!-- Bootstrap CSS -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    
    <!-- Plotly -->
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    
    <!-- Socket.IO -->
    <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
    
    <style>
        body {
            background-color: #f5f5f5;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .stat-card {
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        .stat-label {
            color: #888;
            font-size: 0.9em;
        }
        .alert-item {
            padding: 10px;
            margin: 5px 0;
            border-radius: 5px;
            border-left: 4px solid #f44336;
            background: #ffebee;
        }
        .status-good { color: #4CAF50; }
        .status-warning { color: #FF9800; }
        .status-danger { color: #f44336; }
        .gauge-container {
            height: 250px;
        }
        .chart-container {
            height: 400px;
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="container">
            <h1>🔧 PMM Predictive Maintenance Dashboard</h1>
            <p>Real-time engine failure prediction with zero-forgetting AI</p>
        </div>
    </div>
    
    <div class="container">
        <!-- Status Cards -->
        <div class="row">
            <div class="col-md-3">
                <div class="stat-card">
                    <div class="stat-value" id="monitored-count">0</div>
                    <div class="stat-label">Engines Monitored</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="stat-card">
                    <div class="stat-value status-danger" id="alert-count">0</div>
                    <div class="stat-label">High Risk Engines</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="stat-card">
                    <div class="stat-value status-good" id="healthy-count">0</div>
                    <div class="stat-label">Healthy Engines</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="stat-card">
                    <div class="stat-value" id="samples-count">0</div>
                    <div class="stat-label">Samples Processed</div>
                </div>
            </div>
        </div>
        
        <!-- Main Charts -->
        <div class="row">
            <div class="col-md-6">
                <div class="stat-card">
                    <h5>Failure Probability</h5>
                    <div id="gauge-chart" class="gauge-container"></div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="stat-card">
                    <h5>Uncertainty Level</h5>
                    <div id="uncertainty-gauge" class="gauge-container"></div>
                </div>
            </div>
        </div>
        
        <div class="row">
            <div class="col-md-8">
                <div class="stat-card">
                    <h5>Historical Predictions</h5>
                    <div id="history-chart" class="chart-container"></div>
                </div>
            </div>
            <div class="col-md-4">
                <div class="stat-card">
                    <h5>Recent Alerts</h5>
                    <div id="alerts-container" style="max-height: 400px; overflow-y: auto;">
                        <p class="text-muted">No alerts</p>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="row">
            <div class="col-12">
                <div class="stat-card">
                    <h5>Sensor Readings</h5>
                    <div id="sensors-chart" class="chart-container"></div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        const socket = io();
        
        let historyData = {
            time: [],
            failure_prob: [],
            uncertainty: []
        };
        
        // Initialize charts
        function initCharts() {
            // Failure probability gauge
            Plotly.newPlot('gauge-chart', [{
                type: "indicator",
                mode: "gauge+number+delta",
                value: 0,
                title: { text: "Failure Risk %" },
                delta: { reference: 0 },
                gauge: {
                    axis: { range: [null, 100] },
                    bar: { color: "darkblue" },
                    steps: [
                        { range: [0, 30], color: "#4CAF50" },
                        { range: [30, 70], color: "#FF9800" },
                        { range: [70, 100], color: "#f44336" }
                    ],
                    threshold: {
                        line: { color: "red", width: 4 },
                        thickness: 0.75,
                        value: 80
                    }
                }
            }], {
                paper_bgcolor: "white",
                font: { color: "black", family: "Arial" }
            });
            
            // Uncertainty gauge
            Plotly.newPlot('uncertainty-gauge', [{
                type: "indicator",
                mode: "gauge+number",
                value: 0,
                title: { text: "Uncertainty" },
                gauge: {
                    axis: { range: [0, 1] },
                    bar: { color: "purple" },
                    steps: [
                        { range: [0, 0.3], color: "#E8EAF6" },
                        { range: [0.3, 0.7], color: "#9FA8DA" },
                        { range: [0.7, 1], color: "#5C6BC0" }
                    ]
                }
            }], {
                paper_bgcolor: "white",
                font: { color: "black", family: "Arial" }
            });
            
            // History chart
            Plotly.newPlot('history-chart', [
                {
                    y: [],
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Failure Prob',
                    line: { color: '#667eea' }
                },
                {
                    y: [],
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Uncertainty',
                    line: { color: '#764ba2' },
                    yaxis: 'y2'
                }
            ], {
                xaxis: { title: 'Time' },
                yaxis: { title: 'Failure Probability', range: [0, 1] },
                yaxis2: {
                    title: 'Uncertainty',
                    overlaying: 'y',
                    side: 'right',
                    range: [0, 1]
                },
                showlegend: true
            });
            
            // Sensor chart
            Plotly.newPlot('sensors-chart', [{
                y: [],
                type: 'bar',
                marker: { color: '#667eea' }
            }], {
                xaxis: { title: 'Sensor ID' },
                yaxis: { title: 'Value (normalized)' }
            });
        }
        
        // Update charts with new data
        function updateCharts(data) {
            // Update gauges
            Plotly.update('gauge-chart', {
                value: [data.failure_probability * 100]
            });
            
            Plotly.update('uncertainty-gauge', {
                value: [data.uncertainty]
            });
            
            // Update history
            historyData.time.push(new Date(data.timestamp));
            historyData.failure_prob.push(data.failure_probability);
            historyData.uncertainty.push(data.uncertainty);
            
            // Keep last 100 points
            if (historyData.time.length > 100) {
                historyData.time.shift();
                historyData.failure_prob.shift();
                historyData.uncertainty.shift();
            }
            
            Plotly.update('history-chart', {
                y: [historyData.failure_prob, historyData.uncertainty]
            }, {}, [0, 1]);
            
            // Update sensor readings
            if (data.sensor_readings) {
                Plotly.update('sensors-chart', {
                    y: [data.sensor_readings]
                });
            }
            
            // Update stats
            document.getElementById('samples-count').textContent = data.sample_count || 0;
            document.getElementById('monitored-count').textContent = data.engines_count || 1;
            document.getElementById('alert-count').textContent = data.alert_count || 0;
            document.getElementById('healthy-count').textContent = 
                (data.engines_count || 1) - (data.alert_count || 0);
        }
        
        // Add alert to list
        function addAlert(alert) {
            const container = document.getElementById('alerts-container');
            const alertDiv = document.createElement('div');
            alertDiv.className = 'alert-item';
            alertDiv.innerHTML = `
                <strong>${alert.engine_id}</strong><br>
                ${alert.message}<br>
                <small>${new Date(alert.timestamp).toLocaleTimeString()}</small>
            `;
            container.insertBefore(alertDiv, container.firstChild);
            
            // Remove old alerts
            while (container.children.length > 10) {
                container.removeChild(container.lastChild);
            }
        }
        
        // Socket.IO event handlers
        socket.on('connect', function() {
            console.log('Connected to server');
        });
        
        socket.on('prediction_update', function(data) {
            updateCharts(data);
        });
        
        socket.on('alert', function(alert) {
            addAlert(alert);
        });
        
        // Initialize
        initCharts();
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    """Main dashboard page."""
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for predictions."""
    data = request.json
    sensor_data = torch.FloatTensor(data['sensors']).unsqueeze(0)
    
    if state.model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    with torch.no_grad():
        recon, comps = state.model.forward_with_uncertainty(
            sensor_data,
            return_components=True
        )
        
        uncertainty = comps['total_uncertainty'].mean().item()
        error = torch.nn.functional.mse_loss(recon, sensor_data).item()
    
    result = {
        'failure_probability': min(error * 10, 1.0),  # Scale to 0-1
        'uncertainty': uncertainty,
        'timestamp': datetime.now().isoformat(),
        'should_alert': error > 0.1 or uncertainty > 0.7
    }
    
    # Add to history
    state.history.append(result)
    
    # Send to all connected clients
    socketio.emit('prediction_update', {
        **result,
        'sample_count': len(state.history),
        'engines_count': len(state.engines),
        'alert_count': sum(1 for r in state.history if r['should_alert']),
        'sensor_readings': data['sensors']
    })
    
    # Send alert if needed
    if result['should_alert']:
        alert = {
            'engine_id': data.get('engine_id', 'Unknown'),
            'message': f"High failure risk detected (prob={result['failure_probability']:.2%})",
            'timestamp': result['timestamp']
        }
        state.alerts.append(alert)
        socketio.emit('alert', alert)
    
    return jsonify(result)


def load_model(model_path, simulation_mode=False):
    """Load trained model or create dummy for simulation."""
    import os
    
    if simulation_mode and not os.path.exists(model_path):
        print("⚡ Simulation mode: Creating dummy model...")
        state.model = UncertaintyPMM(latent_dim=21, estimate_uncertainty=True)
        state.model.eval()
        print("✅ Dummy model created for simulation")
        return
    
    print(f"Loading model from {model_path}...")
    try:
        state.model = UncertaintyPMM(latent_dim=21, estimate_uncertainty=True)
        state_dict = torch.load(model_path, map_location='cpu')
        state.model.load_state_dict(state_dict, strict=False)
        state.model.eval()
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Creating dummy model instead...")
        state.model = UncertaintyPMM(latent_dim=21, estimate_uncertainty=True)
        state.model.eval()
        print("✅ Using dummy model")


def load_turbofan_data():
    """Load real turbofan test data."""
    import pandas as pd
    from pathlib import Path
    from sklearn.preprocessing import StandardScaler
    
    try:
        data_dir = Path('/Users/dawsonblock/Pseudo memory/6. Turbofan Engine Degradation Simulation Data Set-CMAPSSData')
        test_file = data_dir / 'test_FD001.txt'
        
        # Load test data
        sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
        index_cols = ['unit_id', 'time_cycle']
        setting_cols = ['setting_1', 'setting_2', 'setting_3']
        all_cols = index_cols + setting_cols + sensor_cols
        
        df = pd.read_csv(test_file, sep=r'\s+', header=None, names=all_cols)
        
        # Scale the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df[sensor_cols].values)
        
        print(f"✅ Loaded {len(df)} real turbofan test samples")
        return df, scaled_data, sensor_cols
    except Exception as e:
        print(f"⚠️  Could not load turbofan data: {e}")
        return None, None, None


def simulate_data_stream():
    """Stream real turbofan test data (not random)."""
    # Try to load real data
    df, scaled_data, sensor_cols = load_turbofan_data()
    
    if scaled_data is None:
        # Fallback to random data if load fails
        print("Using random data fallback...")
        engine_id = 1
        while True:
            sensors = np.random.randn(21).tolist()
            try:
                with app.test_client() as client:
                    response = client.post('/api/predict', json={
                        'engine_id': f'Engine-{engine_id}',
                        'sensors': sensors
                    })
            except Exception as e:
                print(f"Error in simulation: {e}")
            engine_id = (engine_id % 5) + 1
            time.sleep(1)
        return
    
    # Stream real turbofan data
    print("Streaming real turbofan test data...")
    idx = 0
    
    while True:
        # Get real sensor data
        row = df.iloc[idx]
        engine_id = int(row['unit_id'])
        sensors = scaled_data[idx].tolist()
        
        # Make prediction with real data
        try:
            with app.test_client() as client:
                response = client.post('/api/predict', json={
                    'engine_id': f'Engine-{engine_id}',
                    'sensors': sensors
                })
        except Exception as e:
            print(f"Error in prediction: {e}")
        
        # Move to next sample, loop back if at end
        idx = (idx + 1) % len(df)
        time.sleep(1)  # 1 Hz update rate


def main():
    """Start the dashboard."""
    import argparse
    
    parser = argparse.ArgumentParser(description='PMM Dashboard')
    parser.add_argument('--model', type=str,
                       default='turbofan_results/pmm_turbofan.pt',
                       help='Path to trained model')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to run server on')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to')
    parser.add_argument('--simulate', action='store_true',
                       help='Simulate real-time data stream')
    
    args = parser.parse_args()
    
    # Load model
    load_model(args.model, simulation_mode=args.simulate)
    
    # Start simulation thread if requested
    if args.simulate:
        print("Starting data simulation...")
        sim_thread = threading.Thread(target=simulate_data_stream, daemon=True)
        sim_thread.start()
    
    # Start server
    print(f"\n🚀 Dashboard starting on http://{args.host}:{args.port}")
    print(f"\nOpen your browser and navigate to:")
    print(f"  http://localhost:{args.port}")
    print(f"\nPress Ctrl+C to stop\n")
    
    socketio.run(app, host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
