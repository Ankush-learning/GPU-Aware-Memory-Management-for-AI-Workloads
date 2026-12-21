FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml setup.py ./
COPY allocator ./allocator
COPY python ./python
COPY benchmarks ./benchmarks
COPY models ./models
COPY scripts ./scripts
COPY backend/requirements.txt ./backend/requirements.txt

RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124 && \
    python3 -m pip install --no-cache-dir numpy matplotlib && \
    python3 -m pip install --no-cache-dir -r backend/requirements.txt

# Build Linux shared library (libgpu_aware_allocator.so) if CMake & g++ succeed
RUN python3 scripts/build_native.py || true

COPY backend ./backend
COPY results ./results

EXPOSE 8000

CMD ["python3", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
