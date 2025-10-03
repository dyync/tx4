#!/bin/bash

# Activate virtual environment
source /opt/venv/bin/activate

# Set environment variables for optimal performance
export SPCONV_ALGO=native
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/workspace/TRELLIS:$PYTHONPATH

# Create necessary directories
mkdir -p /workspace/logs /workspace/videos /workspace/outputs /workspace/assets

# Start supervisord which manages both nginx and our app
echo "Starting TRELLIS production server..."
exec /usr/bin/supervisord -c /etc/supervisor/conf.d/supervisord.conf