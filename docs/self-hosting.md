# Self-hosting the client app

The client app is a small FastAPI service around the local `amlab` CLI. It runs on one
host, starts each model build as a local process, and uses Docker for the per-fold
sandbox. It is not a multi-tenant hosted service: serve it to people you trust, behind
your own network or authentication layer.

## What you need

- Python 3.11+ (3.12 is the reference) on the host.
- Docker with the sandbox image built.
- An API key for the configured LLM provider.
- A writable directory for runs (models, ledgers, reports) and uploads.
- Plan for several GB of disk per concurrent run, plus the uploaded datasets.

The dashboard process itself is lightweight. Each run starts its own sandbox
containers and uses the provider API, so the real limits are CPU, memory, Docker
capacity, and your LLM budget.

## Install

```
git clone <your fork> amlab
cd amlab
python -m venv .venv
.venv/Scripts/activate            # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.lock
pip install --no-deps -e .
docker build -f docker/sandbox.Dockerfile -t amlab-sandbox:0.2.0 .
```

`python-multipart` is part of the dashboard dependencies, so uploads work on a clean
install.

## Configure

```
cp .env.example .env
```

Fill in the provider key and, if needed, the overrides:

```
SOVEREIGNEG_API_KEY=...
AMLAB_LLM_PROVIDER=openai_compatible
AMLAB_LLM_MODEL=SovereignEG/Qwen3.8-27B-FP8
AMLAB_LLM_BASE_URL=https://backend.sovereigneg.com/v1
AMLAB_LLM_API_KEY_ENV=SOVEREIGNEG_API_KEY
AMLAB_SANDBOX_BACKEND=docker
AMLAB_SANDBOX_IMAGE=amlab-sandbox:0.2.0
AMLAB_RUNS_DIR=runs
```

The app loads `.env` on startup, so the plain `uvicorn` command is enough. Real
environment variables win over `.env`, which lets a service manager inject secrets
without editing the file.

Check the provider before starting the service:

```
amlab llm-check
```

## Run

```
uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. The research view is at `/lab`. `GET /health`
returns `{"status": "ok"}` for a reverse proxy or uptime monitor.

Use `--workers 1`. Run processes and their status are tracked in memory, so multiple
workers would not see each other's runs. Start one process and let it own the machine's
runs; if you need more capacity, add hosts rather than workers.

By default a client may request up to 40 experiments with the advanced control. Raise
the ceiling for trusted operators, or lower it to protect a shared budget:

```
AMLAB_MAX_EXPERIMENTS=24
```

## Serve it to other people

Keep the app on localhost and put a reverse proxy in front of it with TLS and
authentication. The app has no user accounts, and it starts local processes, so never
expose port 8000 directly to the internet.

Give the service account access to Docker. That is effectively root-equivalent on the
host, so isolate the host from other workloads.

For a persistent Linux service, a minimal systemd unit:

```
[Unit]
Description=amlab client app
After=docker.service
Requires=docker.service

[Service]
WorkingDirectory=/srv/amlab
EnvironmentFile=/srv/amlab/.env
ExecStart=/srv/amlab/.venv/bin/uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5
User=amlab

[Install]
WantedBy=multi-user.target
```

`EnvironmentFile` is optional because the app reads `.env` itself; it is useful when the
secrets live outside the checkout.

## Persistence and limits

- Keep `AMLAB_RUNS_DIR` on a persistent disk. A run is finished only when its
  `ledger.jsonl` and `scorecard.json` are present; the ledger is the evidence trail.
- Keep uploads under `AMLAB_CLIENT_DATA_DIR` (default `data/client`) if clients should
  see them again after a restart.
- Back up the runs directory, not just the database-free app. There is no other state.
- Set a container memory/CPU limit on the host, and an LLM budget at the provider. The
  app also enforces per-run experiment, wall-time, and token caps.
- `AMLAB_DASHBOARD_READ_ONLY=1` turns the client write endpoints off and leaves the
  research view available.

## Upgrade

```
git pull
.venv/Scripts/pip install -r requirements.lock
.venv/Scripts/pip install --no-deps -e .
docker build -f docker/sandbox.Dockerfile -t amlab-sandbox:0.2.0 .
```

Restart the service. Existing runs stay readable; new runs use the new code and image.
Keep the previous image tag if you need to reproduce an older run.
