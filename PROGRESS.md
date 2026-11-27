# Implementation progress

Log of implementation work against [docs/project.md](docs/project.md) and
[docs/requirements.md](docs/requirements.md). Newest entries first.

## 2026-11-27 - Docker sandbox verified; baseline trail and LLM key errors fixed

### Done

- **Docker sandbox exercised.** Built `amlab-sandbox:0.1.0` (Docker 29.1.3) and ran the
  `docker`-marked suite. The original 11 attacks were contained, but the file attacks
  targeted host paths that are not mounted in the container, so they failed with "not
  found" before the read policy was tested. Added Docker-only tests that hit real
  container paths:
  - writes to the read-only input mount, the runner script and the root filesystem, plus
    `os.open` and `os.remove` on the input mount: all stopped as `violation`;
  - a benign pipeline runs and returns predictions (so containment is not just "every job
    fails");
  - host secrets (`ANTHROPIC_API_KEY`) are absent from the container environment;
  - a memory bomb under a 256 MB cap ends as `oom`; a sleep past the limit ends as `timeout`.
- **End-to-end runs on Docker.** Added C4 (guarded, Critic verification, lockbox) and C2
  (free-form, lockbox predict job) runs on the Docker backend; both complete with an
  intact, complete ledger. The CLI baseline (`amlab baseline` with
  `AMLAB_SANDBOX_BACKEND=docker`) also runs on a dev instance.
- **Baseline trail fixed.** Baseline runs (C0, C0g, C1) did not record the sandbox
  backend, split plan, lockbox or verdict, and their scorecard printed `metric: ?`.
  They now log `split_plan` (with the lockbox fingerprint), `lockbox` and `verdict`, record
  the backend in `run_started`, and write their own scorecard with the metric and goal,
  as LLM runs do (including baseline jobs in the matrix).
- **Missing API key.** `amlab llm-check` without a key crashed with an SDK `TypeError`.
  The Anthropic provider now fails at construction with the variable to set (unless
  `ANTHROPIC_AUTH_TOKEN` is present), and the CLI prints configuration errors as one line
  with exit code 2.

### Tests performed

- `pytest` (everything, Docker included): **136 passed, 0 failed, 7 min 29 s.**
- Coverage 91% overall; harness 90%, gates 93-100%, splits 91%, sandbox executor 90%.
- `ruff check src tests apps`: clean. `mypy` (49 files): clean.

### Still open

- **No live LLM run.** There is no `.env` with a key on this machine. Next: add the key,
  run `amlab llm-check`, then `amlab matrix --matrix configs/matrix/pilot.yaml` to
  measure cost per run and calibrate the provisional thresholds.
- Evaluation datasets (benchmark owner), AutoGluon (optional extra) and the Windows
  local-backend memory limit are unchanged from the entry below.
- Cosmetic: langgraph prints a `LangChainPendingDeprecationWarning` at CLI start-up. It
  is harmless, and langchain re-arms its own filter on import, so it is left alone.

## 2026-11-27 - Core platform implemented (phases 1-3 of the plan, plus phase 4 tooling)

### State at the start

The repository held documentation only (no `src/`, tests, configs or CI). Phase 1 was the
first incomplete phase, so implementation started from the scaffold and the shared
contracts.

### Completed, by requirement

| Requirement | Where | Status |
| --- | --- | --- |
| FR-1 Goal contract | `src/amlab/contracts/goal.py` | Done: typed, contradictions rejected, columns checked against the dataset |
| FR-2 Split manager + lockbox | `src/amlab/splits/` | Done: duplicate + group merging (connected components), forward chaining for a time column, lockbox from the latest block, read-once lockbox |
| FR-3 Data auditor | `src/amlab/audit/` | Done: selection pool only; missingness, imbalance, duplicates, ID-like, datetime-like, grouped single-feature strength, exact value-to-class mapping |
| FR-4 Constrained interface | `src/amlab/gates/code_scan.py`, `sandbox/runner.py` | Done: `build_pipeline()` (guarded) or `run(X, y)` (free-form); the harness fits the whole pipeline per fold |
| FR-5 Sandbox | `src/amlab/sandbox/` | Done: fresh process per job, Docker and local backends, audit-hook policy, predictions only, resource caps |
| FR-6 Evaluation harness | `src/amlab/evaluation/` | Done: metrics only outside the sandbox, parallel folds, permuted-label CV, permutation importance, one-shot lockbox |
| FR-7 Gates G0-G8 + gatekeeper | `src/amlab/gates/` | Done: Pass/Fail/Suspect/N-A kept separate, no weighted score, Fail cannot be overridden |
| FR-8 Experimenter | `src/amlab/agents/experimenter.py` | Done: stateless turns over contract, audit and ledger summary; run/submit/stop; one retry on bad output |
| FR-9 Critic | `src/amlab/agents/critic.py` | Done: never sees the Experimenter's rationale; menu-only requests; unusable output counts as a veto; self-review mode for C6 |
| FR-10 Verification runner | `src/amlab/verification/` | Done: drop-feature, group-split, time-split, permutation importance |
| FR-11 Ledger | `src/amlab/ledger/` | Done: append-only JSONL with a SHA-256 hash chain; `amlab verify-ledger` |
| FR-12 Benchmark + oracle | `src/amlab/benchmark/` | Done: F1-F4 injectors, hard negatives, platform/hidden layout, sanity test, ground-truth labels |
| FR-13 Baselines | `src/amlab/baselines/` | Done: C0, C0g, C1 (C1 needs the optional `autogluon` extra) |
| FR-14 Runner, reporting, dashboard | `src/amlab/runner/`, `src/amlab/reporting/`, `apps/dashboard/` | Done: resumable interleaved matrix, scorecards, KPIs with bootstrap intervals, read-only dashboard with replay |
| Orchestration | `src/amlab/orchestration/` | Done: LangGraph loop, budgets (experiments, wall time, separate token caps), configurations C2-C6 |
| LLM layer | `src/amlab/llm/` | Done: provider-neutral interface; `anthropic`, `openai_compatible`, `scripted`; registry; `.env` and YAML config; pinning; metering; tracing; dev-only cache |

### Implementation decisions

- **Provider-agnostic LLM.** Agents depend only on `LLMClient.complete(system, messages)`.
  The Anthropic provider uses the official SDK; `temperature` is sent only when set,
  because current Claude models reject sampling parameters (depth is set with `effort`).
  Matrix runs pin the whole config per role and ignore environment overrides.
- **No server-side model fallback.** A fallback to another model would break the pinned
  backbone, so a refusal is raised as `LLMRefusal` and recorded instead.
- **Lockbox features reach the sandbox once.** Scoring a fitted model needs its code, so
  after the loop the lockbox features (never labels) go to one prediction job. `docs/arch.md`
  invariant 1 now says this explicitly.
- **Models never leave the sandbox as objects.** They are pickled and unpickled only inside
  sandbox processes; the harness reads `.npy` predictions with `allow_pickle=False`.
- **Free-form submissions (C2, C5)** define `run(X, y) -> (model, cv_score)`. The claimed
  score is the agent's own. The harness also re-runs the same procedure on its folds, hidden
  from the agent, so claim error can be reported both ways.
- **Suspect handling.** Shortcut candidates are excluded under the binding audit (C3, C4,
  C6); after the lockbox check, the run measures the CV cost of that exclusion. A Suspect
  submission stays provisional and the loop continues. If nothing is accepted by the end,
  the last provisional candidate is reported as Suspect.
- **G2 warnings vs. Fail.** Exact twins across folds fail. Near-twins (leave-one-column-out
  hashing) and undeclared entity-like columns only warn, as the requirements specify.
- **Critic precision (KPI).** A veto counts as a hit when its concerns name the injected
  fault's column or keywords from the hidden manifest. This is an approximation, to be
  checked in the manual audit.
- **C0 uses a random forest** so it memorizes near-twins. That way F2 shows up in the
  sanity test, as it would in a naive pipeline.
- **F3 calibration.** The temporal trap was strengthened (8 blocks, 97% fidelity) after the
  sanity test found it too weak at 1,800 rows.

### Tests performed

- `pytest -m "not docker"` on the local sandbox backend: unit, integration (end-to-end C2,
  C3, C4, C5 runs with scripted LLMs, budget caps, LLM errors, tampering), security (11
  attacks x static scan + local sandbox), benchmark (layout, determinism, oracle breaks
  each fault, sanity), verification menu, C6 self-review, matrix + KPI report, dashboard,
  CLI. **Result: 112 passed, 11 deselected (the Docker-only attack suite), 0 failed,
  5 min 12 s.**
- Coverage: 90% overall; 90% on harness, gates, splits and sandbox (CI target 80%).
  `sandbox/runner.py` runs only in sandbox subprocesses, so it is excluded from coverage,
  but every end-to-end and attack test exercises it.
- `ruff check src tests apps`: clean. `mypy` (49 files): clean.
- Dashboard checked in a browser against a real C4 run: gate table, verdict and ledger
  replay render; ledger chain shown as intact.
- Manual smoke: `amlab build-instances` + `amlab sanity` on both dev manifests, variants
  V0-V3. All 8 instances retained (every fault inflates CV and drops the oracle score;
  clean instances stay honest).

### Remaining issues

- **Docker backend not yet exercised here.** The Docker daemon was not running on the
  development machine, so the `docker`-marked attack suite was skipped. The CI job
  `sandbox-docker` builds the image and runs it. Run it locally with
  `docker build -f docker/sandbox.Dockerfile -t amlab-sandbox:0.1.0 .` and then
  `pytest -m docker`.
- **No live LLM run yet.** Every run here used scripted replies. Pilot cost per run
  (`amlab llm-check`, then `configs/matrix/pilot.yaml`) needs an API key in `.env`.
- **Evaluation datasets** (`data/manifests/eval/`) are for the benchmark owner to add,
  keeping injector parameters secret from the detector builders.
- **Thresholds are provisional** (`configs/gate-thresholds.yaml`, version `provisional-1`)
  until the pilot calibrates them on development instances.
- **AutoGluon (C1)** is an optional extra and is not installed in the reference
  environment. The matrix records C1 as `unavailable` when it is missing.
- **Local backend limits.** On Windows the local backend cannot cap memory, and nothing
  short of Docker isolates the network at the OS level. The matrix refuses the local
  backend unless `allow_local_sandbox` is set.
