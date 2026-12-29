FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    BLENDER_VERSION=5.2.3 \
    BLENDER_MAJOR=5.2 \
    PATH="/opt/blender:/opt/venv/bin:${PATH}"

# System libraries for Blender 5.2 (Cycles OptiX/CUDA + headless EEVEE EGL), FFmpeg, OpenCV, OpenEXR
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    wget \
    xz-utils \
    tar \
    unzip \
    zstd \
    ffmpeg \
    python3 \
    python3-venv \
    python3-pip \
    libgl1 \
    libegl1 \
    libglvnd0 \
    libglx0 \
    libopengl0 \
    libvulkan1 \
    libx11-6 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxrender1 \
    libsm6 \
    libxkbcommon0 \
    libfontconfig1 \
    libfreetype6 \
    libgomp1 \
    libopenexr-dev \
    libglib2.0-0 \
    fonts-dejavu-core \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# Install Blender 5.2.3 LTS (matches Mac Mini studio version)
RUN curl -fSL "https://download.blender.org/release/Blender${BLENDER_MAJOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    -o /tmp/blender.tar.xz \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender \
    && rm -f /tmp/blender.tar.xz \
    && /opt/blender/blender --version

# Isolated Python venv for worker runtime & 2.5D/media jobs
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir \
       runpod>=1.7.0 \
       requests>=2.32.0 \
       boto3>=1.35.0 \
       numpy>=2.0.0 \
       pillow>=10.4.0 \
       opencv-python-headless>=4.10.0 \
       imageio>=2.35.0 \
       OpenEXR>=3.3.0

WORKDIR /app
COPY auto_gpu.py /app/auto_gpu.py
COPY handler.py /app/handler.py

CMD ["/opt/venv/bin/python", "-u", "/app/handler.py"]
