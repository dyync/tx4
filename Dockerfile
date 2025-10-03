FROM nvidia/cuda:11.8-runtime-ubuntu20.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/TRELLIS:$PYTHONPATH
ENV HF_HOME=/workspace/cache/huggingface
ENV TORCH_HOME=/workspace/cache/torch
ENV TZ=UTC

# Set timezone
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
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
    libxi-dev \
    libxmu-dev \
    libglu1-mesa-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Create Python virtual environment
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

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

# Copy ALL application files
COPY app.py .
COPY preload_models.py .
COPY startup.sh .

# Create necessary directories
RUN mkdir -p /workspace/logs /workspace/videos /workspace/outputs /workspace/assets

# Expose port
EXPOSE 1370

# Set the startup script as executable
RUN chmod +x /workspace/startup.sh

# Start the application
CMD ["/workspace/startup.sh"]