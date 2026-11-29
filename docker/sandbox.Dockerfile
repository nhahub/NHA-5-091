# Sandbox image: only the libraries pipelines may import. No amlab code, no data, no keys.
# The runner script is mounted read-only at run time; data arrives through a read-only mount.
# Versions match requirements.lock so local and container runs use the same libraries.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
# libgomp1: OpenMP runtime that lightgbm and xgboost load at import time.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install \
        "numpy==2.2.6" "pandas==2.3.3" "scikit-learn==1.7.2" "scipy==1.15.3" \
        "pyarrow==24.0.0" "xgboost==3.4.1" "lightgbm==4.7.0"

# uid 65534 is "nobody" in the base image; the container also runs with --user 65534:65534.
USER 65534:65534
WORKDIR /tmp
