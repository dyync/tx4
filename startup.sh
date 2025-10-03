#!/bin/bash

# Activate virtual environment
source /opt/venv/bin/activate

# Set environment variables for optimal performance
export SPCONV_ALGO=native
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/workspace/TRELLIS:$PYTHONPATH

# Create necessary directories
mkdir -p /workspace/logs /workspace/videos /workspace/outputs /workspace/assets

# Start the application
echo "=========================================="
echo "🚀 Starting TRELLIS FastAPI Server"
echo "=========================================="
echo "GPU Available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "Port: 1370"
echo "=========================================="

exec python /workspace/app.py