# CUDA 12 Runtime on Ubuntu 24.04 (native Python 3.12; CUDA 12 minor-version compatible with cu124 wheels)
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

# Install Python 3.12, OpenCV runtime libs (libGL/glib), and curl for Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create isolated venv and install locked CUDA 12.4 + TensorRT 10.16 + FastAPI dependencies
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

COPY requirements.txt /app/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /app/requirements.txt

# Copy application code & export/entrypoint scripts ONLY (never bake .engine/.pt into image)
COPY src/ /app/src/
COPY scripts/export_and_benchmark.py /app/scripts/export_and_benchmark.py
COPY scripts/entrypoint.sh /app/scripts/entrypoint.sh
RUN chmod +x /app/scripts/entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
