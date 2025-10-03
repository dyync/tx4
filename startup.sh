#!/bin/bash

# Activate conda environment
source /opt/conda/bin/activate trellis

# Set environment variables
export PYTHONPATH=/workspace/TRELLIS:$PYTHONPATH
export SPCONV_ALGO=native
export CUDA_VISIBLE_DEVICES=0

# Create necessary directories
mkdir -p /workspace/logs /workspace/videos /workspace/outputs /workspace/assets

# Start the application
echo "Starting TRELLIS FastAPI server..."
exec python /workspace/app.py