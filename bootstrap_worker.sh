#!/usr/bin/env bash
# Fast runtime bootstrap for RunPod Serverless on pre-cached runpod/pytorch images
# (Skips automatically if running inside the pre-baked Dockerfile image)
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
export NVIDIA_DRIVER_CAPABILITIES=all
export PATH="/opt/blender:${PATH}"

BLENDER_VER="${BLENDER_VERSION:-5.2.3}"
BLENDER_MAJ="${BLENDER_MAJOR:-5.2}"
RAW_BASE="https://raw.githubusercontent.com/lindeik/studio-gpu-worker/main"

mkdir -p /app

# Fetch latest handler + auto_gpu if not already baked in
if [ ! -f /app/handler.py ]; then
  curl -fsSL "${RAW_BASE}/auto_gpu.py" -o /app/auto_gpu.py
  curl -fsSL "${RAW_BASE}/handler.py" -o /app/handler.py
fi

# Install Blender 5.2.3 in parallel with minimal EGL/X11/FFmpeg libs if not baked in
if [ ! -x /opt/blender/blender ]; then
  echo "[bootstrap] Downloading Blender ${BLENDER_VER} + system libs in parallel..."
  (
    curl -fsSL "https://download.blender.org/release/Blender${BLENDER_MAJ}/blender-${BLENDER_VER}-linux-x64.tar.xz" \
      -o /tmp/blender.tar.xz
    mkdir -p /opt/blender
    tar -xf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender
    rm -f /tmp/blender.tar.xz
  ) &
  BL_PID=$!

  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    ffmpeg xz-utils \
    libgl1 libegl1 libglvnd0 libglx0 libopengl0 libvulkan1 \
    libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 \
    libxkbcommon0 libfontconfig1 libfreetype6 libgomp1 >/dev/null

  python3 -m pip install -q --no-cache-dir runpod boto3 opencv-python-headless OpenEXR imageio >/dev/null

  wait "${BL_PID}"
  echo "[bootstrap] Ready: $(/opt/blender/blender --version | head -n 1)"
fi

exec python3 -u /app/handler.py
