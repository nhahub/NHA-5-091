# Development / runner image: the platform itself. Starts sandbox containers through the
# host Docker socket (mount it only on trusted development machines).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git docker.io \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md requirements.lock ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.lock \
    && pip install --no-cache-dir --no-deps -e .
COPY . .
CMD ["amlab", "--help"]
