# Agentic ML Experimentation Platform

An agentic system for tabular machine learning that is built for **validity by
construction**: an LLM Experimenter and an independent LLM Critic work inside a
deterministic harness that owns the splits, runs untrusted code in a sandbox,
computes metrics outside it, and applies hard validity gates. The product is a
trained model plus an evidence trail and a validity verdict, not a leaderboard
score.

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/project.md](docs/project.md) | Full project document: proposal, research questions, experiment design, benchmark, plan, roles, risks, KPIs |
| [docs/simplified-requirements.md](docs/simplified-requirements.md) | One-page checklist: must-haves, configurations, cut order, deadlines |
| [docs/requirements.md](docs/requirements.md) | Testable functional and non-functional requirements |
| [docs/arch.md](docs/arch.md) | Components, authority order, data flow, isolation rules, LLM providers, sandbox backends |
| [docs/file-structure.md](docs/file-structure.md) | Repository layout and what belongs where |
| [PROGRESS.md](PROGRESS.md) | Implementation log: what is done, decisions, tests, open issues |

## Setup

Python 3.11+ (3.12 is the reference).

```
python -m venv .venv
.venv/Scripts/activate          # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.lock
pip install -r requirements-autogluon.lock   # optional: C1 baseline (AutoGluon, large)
pip install --no-deps -e .
cp .env.example .env            # then fill in the key for your provider
```

Build the sandbox image (needed for evaluation runs; development can use the local backend):

```
docker build -f docker/sandbox.Dockerfile -t amlab-sandbox:0.2.0 .
```

## Choosing the LLM

Edit `configs/llm.yaml` or set variables in `.env`; no code changes are needed.

```
AMLAB_LLM_PROVIDER=anthropic          # or openai_compatible
AMLAB_LLM_MODEL=claude-opus-5-5
AMLAB_LLM_EFFORT=medium
AMLAB_CRITIC_LLM_MODEL=...            # optional per-role override
```

Any OpenAI-compatible endpoint works the same way, for example SovereignEG:

```
SOVEREIGNEG_API_KEY=...
AMLAB_LLM_PROVIDER=openai_compatible
AMLAB_LLM_MODEL=SovereignEG/Qwen3.8-27B-FP8
AMLAB_LLM_BASE_URL=https://backend.sovereigneg.com/v1
AMLAB_LLM_API_KEY_ENV=SOVEREIGNEG_API_KEY
```

Check the connection with one tiny request: `amlab llm-check`.

## Running

```
# one LLM configuration (C2, C3, C4, C5, C6) on a goal contract
amlab run --contract path/to/contract.yaml --config C4 --seed 0

# reference configurations (no LLM)
amlab baseline --contract path/to/contract.yaml --config C0

# benchmark: build instances, then check every fault
amlab build-instances data/manifests/dev/*.yaml --out benchmark-instances/dev
amlab sanity --root benchmark-instances/dev

# evaluation matrix, then the report with bootstrap intervals
amlab matrix --matrix configs/matrix/pilot.yaml
amlab report --results runs/matrix/pilot/results.jsonl

# integrity of a run's ledger
amlab verify-ledger runs/<run>/ledger.jsonl

# read-only dashboard over run ledgers
uvicorn apps.dashboard.app:app --port 8000
```

Every run writes `runs/<run>/ledger.jsonl` (hash-chained, append-only) and
`scorecard.md` / `scorecard.json`.

## Tests

```
pytest -m "not docker"           # unit, integration, security (local sandbox), benchmark
pytest -m docker                 # attack suite against the Docker sandbox (needs the image)
ruff check src tests apps && mypy
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
