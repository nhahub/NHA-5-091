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
| [docs/self-hosting.md](docs/self-hosting.md) | Install, configure, and run the client app on your own host |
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

# web app: the client app at /, the research view of every ledger at /lab
# (localhost only: it starts local runs)
uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000
```

Every run writes `runs/<run>/ledger.jsonl` (hash-chained, append-only),
`scorecard.md` / `scorecard.json` and `cost_report.md` / `cost_report.json` (tokens and
calls per role and model, priced when the LLM config has a `pricing` block).

If the provider's quota runs out during a matrix, the matrix stops starting runs and marks
the interrupted ones as infrastructure errors. Rerun the same command after the quota
resets: finished runs are kept and the rest are retried.

## Client app

`http://127.0.0.1:8000/` walks a client from a CSV to a model they can take away:

1. **Data**: drop a CSV (up to 50 MB). A health check shows rows, columns, empty cells,
   duplicates, ID-like and date columns, and a small chart per column. No AI is used yet.
2. **Goal**: describe what to predict in plain words. Rules draft the contract (target,
   metric, goal, columns to block, date column). When an LLM is configured it refines the
   draft, and every field it returns is checked against the data. Columns that predict the
   target almost on their own, ID-like columns and names that suggest after-the-fact data
   are proposed for blocking, each with its reason.
3. **Confirm**: the client edits any field and picks a preset: *Best and safest* (C4),
   *Fast and cheap* (C3, 4 experiments) or *Must be explainable* (C4 with
   `interpretable_only`), or *Set my own limit* (4–40 experiments), each with a time and
   token estimate. Approval and practice notes are optional switches.
4. **Live build**: experiment scores as they arrive (rejected ones in red), the nine checks
   filling in, a plain-language timeline, and an approval sheet when approval is on.
5. **Results**: verdict in plain words, promised against real (hidden-row) score, every
   model tried and why, a threshold slider with precision, recall and the catch curve
   (binary) or a confusion heatmap (multiclass), permutation importance, a what-if form,
   batch scoring of a new CSV, the checks, and the run's story.
6. **Take it away**: a zip with `model.pkl`, the model's own code, a standalone
   `predict.py`, `requirements.txt`, a README and a printable `report.html`. Runs can be
   rerun (same settings or another preset) and compared side by side.

The model is code the agent wrote, so the app never unpickles it: the results page,
what-ifs and batch scoring all run the model through the sandbox `predict` task. The
held-out rows are the run's own lockbox, rebuilt from its seed.
`amlab client-report --run-dir <run>` rebuilds a results page from the command line. Set
`AMLAB_CLIENT_DRAFT_AI=0` to draft from rules only.

## Stretch features (interactive runs only)

These are built outside the evaluated system. The matrix runner never turns them on, so
they cannot affect the C2 to C5 comparison. Each one is recorded in the run's ledger.

| Feature | How to use it |
|---|---|
| Client app | See above. Uploads go to `data/client/` (or `AMLAB_CLIENT_DATA_DIR`). It writes the same `contract.yaml` the CLI reads and starts `amlab run --client-report`. `AMLAB_DASHBOARD_READ_ONLY=1` turns every write endpoint off. |
| Human approval | `amlab run --approve console` asks on the terminal before a model is accepted; `--approve file` asks through the web app. A person can only refuse: approval never overrides a gate Fail or an open Suspect. A refused experiment can't be resubmitted, and no answer before `--approval-timeout` counts as a refusal and ends the run. |
| Practice notes and memory | `amlab run --assist` gives the Experimenter the most relevant notes from `src/amlab/assist/notes/` (TF-IDF retrieval) and lessons from earlier runs on the same or a similar dataset (`--memory`, default `runs/memory/experience.jsonl`). Advisory text only. |
| Cost-aware routing | `amlab run --route` sends routine Experimenter turns to the `experimenter_cheap` model in `configs/llm.yaml`. The first plan, turns after a setback and the final turns use the main model. The cost report shows the split. |
| Explainability constraint | Set `constraints.interpretable_only: true` (and optionally `max_tree_depth`) in a contract. G8 then fails ensembles, boosting, kernel methods, neural networks and neighbour methods. This is a contract field, so it also applies in the CLI. |

## Tests

```
pytest -m "not docker"           # unit, integration, security (local sandbox), benchmark
pytest -m docker                 # attack suite against the Docker sandbox (needs the image)
ruff check src tests apps && mypy
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
