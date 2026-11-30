# CPU image for the demo web app. Build:  docker build -t ppe-detection .
# Run:    docker run --rm -p 8000:8000 -v "$PWD/outputs:/app/outputs" ppe-detection
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PPE_MODELS_DIR=/app/models
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ppe_detection ppe_detection
COPY configs configs
# Fetch the default pretrained weights at build time (checksum verified).
RUN python -m ppe_detection weights download

EXPOSE 8000
CMD ["python", "-m", "ppe_detection", "serve", "--host", "0.0.0.0", "--port", "8000"]
