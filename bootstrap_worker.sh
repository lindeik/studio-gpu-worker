#!/usr/bin/env bash
# Fast runtime bootstrap for RunPod Serverless on clean nvidia/cuda:12.6.3-runtime-ubuntu24.04
# (Skips automatically if running inside the pre-baked Dockerfile image)
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
export NVIDIA_DRIVER_CAPABILITIES=all
export PATH="/opt/blender:/opt/venv/bin:${PATH}"

BLENDER_VER="${BLENDER_VERSION:-5.2.3}"
BLENDER_MAJ="${BLENDER_MAJOR:-5.2}"
RAW_BASE="https://raw.githubusercontent.com/lindeik/studio-gpu-worker/main"

mkdir -p /app

if [ ! -x /opt/blender/blender ]; then
  echo "[bootstrap] Downloading Blender ${BLENDER_VER} + installing headless libs..."
  curl -fsSL "https://download.blender.org/release/Blender${BLENDER_MAJ}/blender-${BLENDER_VER}-linux-x64.tar.xz" \
    -o /tmp/blender.tar.xz &
  DL_PID=$!

  curl -fsSL "${RAW_BASE}/auto_gpu.py" -o /app/auto_gpu.py
  curl -fsSL "${RAW_BASE}/handler.py" -o /app/handler.py

  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    ffmpeg xz-utils zstd python3 python3-venv python3-pip \
    libgl1 libegl1 libglvnd0 libglx0 libopengl0 libvulkan1 \
    libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 \
    libxkbcommon0 libfontconfig1 libfreetype6 libgomp1 \
    fonts-dejavu-core >/dev/null

  wait "${DL_PID}"
  mkdir -p /opt/blender
  tar -xf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender &
  TAR_PID=$!

  python3 -m venv /opt/venv
  /opt/venv/bin/pip install -q --no-cache-dir \
    runpod requests boto3 numpy pillow opencv-python-headless OpenEXR imageio >/dev/null

  wait "${TAR_PID}"
  rm -f /tmp/blender.tar.xz
  echo "[bootstrap] Ready: $(/opt/blender/blender --version | head -n 1)"
fi

if [ ! -f /app/handler.py ]; then
  curl -fsSL "${RAW_BASE}/auto_gpu.py" -o /app/auto_gpu.py
  curl -fsSL "${RAW_BASE}/handler.py" -o /app/handler.py
fi

PY="/opt/venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
exec "$PY" -u /app/handler.py
