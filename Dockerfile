FROM nvidia/cuda:11.8-runtime-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/TRELLIS:$PYTHONPATH
ENV HF_HOME=/workspace/cache/huggingface
ENV TORCH_HOME=/workspace/cache/torch

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3.10-venv \
    git \
    wget \
    curl \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    libosmesa6 \
    libegl1 \
    libgles2 \
    libopengl0 \
    freeglut3-dev \
    nginx \
    supervisor \
    && rm -rf /var/lib/apt/lists/*

# Create Python virtual environment
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip and install wheel
RUN pip install --upgrade pip wheel

# Clone TRELLIS repository
RUN git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git /workspace/TRELLIS

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Install TRELLIS specific dependencies
RUN pip install \
    xformers \
    flash-attn \
    spconv-cu118 \
    nvdiffrast

# Copy application files
COPY app.py .
COPY preload_models.py .
COPY entrypoint.sh .
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf
COPY nginx.conf /etc/nginx/sites-available/default

# Create necessary directories
RUN mkdir -p \
    /workspace/logs \
    /workspace/videos \
    /workspace/outputs \
    /workspace/assets \
    /workspace/cache/huggingface \
    /workspace/cache/torch \
    /var/log/supervisor

# Preload models (optional - can be commented out for faster builds)
# RUN python preload_models.py

# Expose ports
EXPOSE 1370 80

# Set the entrypoint script as executable
RUN chmod +x /workspace/entrypoint.sh

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:1370/health || exit 1

# Start the application
ENTRYPOINT ["/workspace/entrypoint.sh"]