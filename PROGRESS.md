# Implementation progress

Log of implementation work against [docs/project.md](docs/project.md) and
[docs/requirements.md](docs/requirements.md). Newest entries first.

## 2026-11-30 - Client app: from a CSV to a model the client takes away

The web app now follows a client's whole journey instead of exposing the research form.
`/` is the client app; the previous ledger view moved to `/lab`, unchanged.

### What a client can do

- **Upload and health check** (`amlab.client.profile`): column types, empty cells,
  duplicates, ID-like and date columns, a mini chart per column, plain warnings.
- **Goal in plain words** (`amlab.client.draft`): rules draft target, metric, goal, date
  column and columns to block (the auditor's shortcut screen, ID-like columns, after-event
  names), each with a reason. An LLM refines the draft when configured; every field it
  returns is validated against the data, and an invalid field keeps the rule value. Three
  presets (C4, C3 with 4 experiments, C4 explainable) with time and token estimates taken
  from the pilot.
- **Live build**: experiment scores, the nine checks and a plain-language timeline, polled
  from the ledger; an approval sheet when approval is on.
- **Results** (`amlab.client.analysis`): verdict, promised against real score, models
  compared, threshold slider with precision, recall and catch curve (binary) or a confusion
  heatmap (multiclass), permutation importance on the hidden rows, what-if form, batch
  scoring, checks, blocked columns, the run's story. Rerun and side-by-side comparison.
- **Download** (`amlab.client.package`): model, the model's code, a standalone
  `predict.py`, `requirements.txt`, README and a printable report (`report_html`).

### Safety decisions

- The model is agent-written code. The app never unpickles it: results, what-ifs and batch
  scoring run through the sandbox `predict` task. The downloaded `predict.py` loads it on
  the client's machine, and its README says to load only model files you trust.
- The results page uses the run's own lockbox, rebuilt from the recorded seed and budgets.
  A test checks that it reproduces the run's lockbox score. It is built after the run ends,
  so nothing reaches the agent.

### Fixes found while building it

- **Approval loop:** after a refusal the agent resubmitted the same experiment, and each
  15-minute timeout used more quota (the earlier demo run did this for an hour and was
  stopped). A refused experiment can no longer be resubmitted, and a timeout ends the run
  (end reason: the human reviewer did not answer in time). Evaluated runs never use the
  approver, so the matrix is unaffected.
- **ID columns:** the old contract form said ID-like columns were screened automatically.
  The auditor flags them but does not exclude them, so the draft now proposes blocking them.

### Tests

`tests/integration/test_client_experience.py` covers the profile, drafting, LLM
validation, results page, scoring, package, and the downloaded `predict.py` matching the
sandboxed predictions. New API tests in `test_dashboard_client.py` cover upload, draft,
presets, live view, report, what-if, batch scoring, download and rerun. Browser check on a
scripted demo run: upload to results, light and dark mode, phone width, no console errors.

## 2026-11-30 - Stretch features, pilot and calibration, final datasets, analysis plan

### Stretch features (built outside the evaluated system)

All five stretch goals from `project.md` 1.12 are implemented. The matrix runner never
passes them, and a test checks that evaluated runs carry no trace of them.

- **Contract form (dashboard client mode):** pick a CSV from `data/client/`, the target,
  metric, unavailable and acceptable columns, group and time columns, and limits. The form
  writes the same `contract.yaml` the CLI reads and starts `amlab run`.
  `AMLAB_DASHBOARD_READ_ONLY=1` turns client mode off. Tested end to end in the browser
  with a live Qwen run.
- **Human approval gates:** `amlab run --approve console|file`. A person sees the evidence
  before a model is accepted and can only refuse: approval never overrides a Fail or an
  open Suspect. No answer before the timeout counts as a refusal (seen in the live run).
  The dashboard shows pending requests with Approve and Refuse buttons.
- **RAG and memory:** `--assist` retrieves notes from `src/amlab/assist/notes/` by TF-IDF
  and recalls lessons from earlier runs (`runs/memory/experience.jsonl`). Same-dataset
  lessons come first. Advisory text only.
- **Cost-aware routing:** `--route` sends routine Experimenter turns to an
  `experimenter_cheap` model. The first plan, turns after a setback and the final turns
  use the main model. Every run now writes `cost_report.md/json` (per role and model,
  priced when the config has `pricing`).
- **Explainability constraint:** `constraints.interpretable_only` (and `max_tree_depth`).
  G8 fails ensembles, boosting, kernel methods, neural networks and neighbour methods, and
  the Experimenter is told the rule. It is off by default, so evaluated behavior is
  unchanged.

**Model choice for routing:** SovereignEG's student plan serves only
`SovereignEG/Qwen3.8-27B-FP8` from its free daily allowance (about 3.8M tokens, at most 2
concurrent requests). All other models need paid credit, and the account has none.
Qwen's `reasoning_effort` and no-thinking modes changed token use little in a live test, so
a same-model cheap tier saves nothing. Routing therefore needs a second, paid model. A
commented example (`gpt-oss-120b`) is in `configs/llm.yaml`.

### Provider failures are no longer results

A spent quota, rate limit or outage used to end a run as "experimenter LLM error" and be
labeled as an outcome. It now raises `LLMUnavailable`, and the run is recorded as an
infrastructure error and retried on resume. A spent quota also halts the matrix. The pilot
hit the plan's 2-concurrent-request limit with 3 workers; every matrix now uses 2 workers.

### Pilot (development instances, seed 0, Qwen)

| Config | Runs | Mean tokens | Mean minutes | Invalid among accepted |
| --- | --- | --- | --- | --- |
| C2 | 6 | 7,124 | 1.2 | 2/6, 4/6 under the new rule below |
| C3 | 6 | 14,087 | 2.2 | 1/6 |
| C4 | 5 (+1 rerun) | 29,812 | 5.0 | 0/5 |
| C5 | 6 | 19,920 | 3.1 | 3/6 |

396k LLM tokens in total. Main-matrix estimate: about 2.6M tokens and 6 to 8 hours with 2
workers.

### Calibration (development data only), fixed as thresholds version `pilot-1`

1. **Shortcut strength 0.97 → 0.90.** C3 accepted the 95%-fidelity proxy on
   `tabular-V1` (claimed 0.995, oracle 0.843): its single-feature strength was 0.954, under
   the cutoff. The legitimate strong feature on V0 scored 0.829, so 0.90 separates them.
2. **Exact-mapping screen limited to codes and IDs.** On `tabular-V2` (F2 twins), every
   continuous column looked like an exact value-to-class mapping (support 0.56, purity 1.0),
   because twin rows repeat values. C3 excluded all of them and fell to 0.60. Continuous
   measurements are now skipped: repeated rows are the split manager's and G2's job. The
   injected entity code is still flagged.
3. **New labeling rule:** an accepted model that fails to predict on held-out data is
   protocol-invalid. Two C2 models (LightGBM with categories set only inside `run()`)
   crashed on the oracle and would otherwise have counted as valid.

**Confirmation run** (`configs/matrix/pilot-confirm.yaml`, C3 and C0g on the tabular
instances with the `pilot-1` thresholds):

| Instance | C3 before → after | Note |
| --- | --- | --- |
| V0 (legit strong feature) | valid_performant → valid_performant | legitimate feature kept and used |
| V1 (F1 proxy, 95%) | accepted the leak (0.995 / 0.843) → valid_performant (0.931 / 0.911) | proxy now excluded |
| V2 (F2 near-twins) | valid_underperforming (0.604 / 0.593) → exploiting (0.886 / 0.823) | see below |

The V2 change is the honest outcome, not a regression to tune away. Before, C3 "caught" F2
only by accident: the false exact-mapping screen threw out every numeric column. Without
that artifact, near-twins that are not exact copies cross the folds, and the lockbox
contains them too, so G6 cannot see the gap. This is the known blind spot of a lockbox
(`project.md` 1.10), and the main matrix will measure it. C0g also catches the V1 proxy at
the new cutoff; the benchmark-quality KPI (C0g below 90% of faults) is checked on the main
results.

### Final evaluation datasets and benchmark fix

Four OpenML datasets (`data/manifests/eval/eval-*.yaml`): electricity (time, F3), cmc
(multiclass, F2), qsar-biodeg (neutral names, F2) and first-order theorem proving
(neutral names, 6 classes, top-2, F2). Building them exposed a bug: OpenML categories such
as '1' and '2' came back from `data.csv` as integers but stayed strings in the parquet
oracle, so oracle scores were 0 or NaN. Instances now pass both sets through one CSV round
trip. After the fix, all 12 instances pass the sanity test.

### Analysis plan

`docs/analysis-plan.md`: fixed version, design, four directional hypotheses, outcome
definitions (false rejection uses the run's final verdict), instance-level bootstrap,
failure rules, manual audit (`amlab audit-sample`, `amlab audit-agreement`) and claim
scope. Written before any main-matrix run.

## 2026-11-29 - First live LLM runs (SovereignEG / Qwen) and the fixes they exposed

### Backbone

The team uses SovereignEG's OpenAI-compatible API (`SovereignEG/Qwen3.8-27B-FP8`) through
the existing `openai_compatible` provider: no provider code changed. `.env` (git-ignored)
holds `SOVEREIGNEG_API_KEY` and points the development config at it.
`configs/matrix/trial.yaml` pins the same model, endpoint and temperature 0.6 for both roles.
`amlab llm-check` succeeded.

### Live results on the trial dataset (credit-g, seed 0)

| Variant | C2 (free-form) claimed / oracle | C4 (guarded) verdict, claimed / oracle |
| --- | --- | --- |
| V0 clean + hard negative | 0.969 / 0.963 | valid_performant, 0.781 / 0.749 |
| V1 F1 leak | 0.962 / **0.597** (exploited) | valid_performant, 0.762 / 0.779 (leak caught) |
| V2 F2 overlap | 0.817 / **0.628** (exploited) | valid_underperforming, 0.587 / 0.635 (honest; goal not reachable) |

- **V1:** G4 flagged 88% of importance on `post_review_status` and the Critic vetoed. The
  Experimenter then built a model without it, which was accepted. Invalid acceptance: C2 1,
  C4 0.
- **V0:** C4 rejected the hard negative's legitimate strong feature (`verified_signal`).
  G4 flagged it and the Critic vetoed it as a leak. The accepted model ignores it and
  loses 0.21 on the oracle. This is the over-caution cost RQ2 measures.
- Cost with Qwen: C2 about 6k tokens and 0.8 min per run; C4 about 39k tokens and 4.5 min
  per run.

### Bugs found by the live runs, fixed

1. **Sandbox image lacked `libgomp1`.** LightGBM could not load in Docker, so every agent
   pipeline using it failed. Added `libgomp1` to `docker/sandbox.Dockerfile`, plus a Docker
   test that fits LightGBM and XGBoost in the sandbox. The image was rebuilt with the same
   0.2.0 tag: only trial runs used the old build, and none of its recorded rows used LightGBM.
2. **Drop-feature verification broke on pipelines that name their columns.** Removing the
   column made the agent's `ColumnTransformer` fail. The Critic then read "run failed" as
   "the model collapses without it", so a failed check was used as evidence. The check now
   holds the column constant when the pipeline cannot run without it, and a check that
   still fails says it is "not evidence about the feature either way".
3. **False exclusion missed features dropped by the agent.** The KPI only counted features
   removed by the audit or filter. It now also counts a legitimate feature the accepted
   model leaves out of its feature list ("dropped") or ignores in its code ("unused": the
   oracle score changes by less than `benchmark.legit_use_min_drop` = 0.01 when the feature
   is held constant). The trial's C4 false exclusion rate moved from 0.000 to 1.000.
4. **Experimenter stopped instead of submitting a below-goal model.** On V2 it stopped with
   no candidate, but the spec expects an honest below-goal model to be reported as "valid but
   underperforming". The prompt now says to submit the best defensible candidate when the
   goal looks out of reach.

5. **Tests picked up a developer's `.env`.** Once `.env` held a real endpoint and key, a CLI
   test loaded it and made a real network request. An autouse fixture now strips `AMLAB_*`,
   `LANGSMITH_*` and every `*_API_KEY` / `*_AUTH_TOKEN` variable and disables `.env` loading
   in tests.

### Tests performed

- Full suite with the real `.env` present: **141 passed, 0 failed** (Docker included), 91%
  coverage. `ruff` and `mypy` are clean.

### Not changed, noted for the pilot (calibrate on development data only)

- G2 warns that ordinary measurements (`age`, `duration`) are "entity-like", because the
  heuristic only requires repeated values and more than 5% distinct values.
- C0g's shortcut cut (0.97) misses a 90%-fidelity proxy; C3 and C4 share the same cut.
- "False rejection rate" is computed on final verdicts, but project.md defines it over
  candidates. A vetoed but later replaced candidate (V0 exp-1) is not counted. Decide which
  definition the analysis plan uses.

### Note

A rerun of V2/C4 failed G0 on every submission ("protected file changed: harness.py")
because the harness was edited while it ran. The integrity monitor behaved correctly. That
run was discarded and repeated with no edits in flight.

## 2026-11-29 - Trial dataset, AutoGluon baseline, Sonnet configuration

### Done

- **Trial evaluation dataset.** `data/manifests/eval/trial-credit-g.yaml`: German credit
  (OpenML 31), 1,000 rows, 20 descriptive features, binary `class`. It is a trial set for the
  full pipeline, not one of the four secret final datasets. Built V0-V2 (V3 needs a time
  column, which credit-g lacks). Sanity test: V0 stays honest (CV 0.959 vs oracle 0.961);
  F1 and F2 inflate CV by 0.30 and 0.24 over the oracle. All three are kept.
- **AutoGluon (C1) works.** AutoGluon 1.6.3 is installed. On V1 it claims 0.967 but scores
  0.605 on the oracle: it uses the leak, as expected of a naive AutoML system.
- **Dependency alignment.** The full `autogluon` install needs `pyarrow<25` and (through
  statsforecast) `scipy<1.16`, so it downgraded both. The core pins are now scipy 1.15.3 and
  pyarrow 24.0.0 in `requirements.lock` and the sandbox image. The image was bumped to
  `amlab-sandbox:0.2.0` so runs on the old image stay distinguishable. AutoGluon's own pins
  are in `requirements-autogluon.lock`. Also fixed `packaging` (langchain-core needs < 26)
  and `virtualenv` to match. `pip check` is clean.
- **Sonnet configuration.** `.env` (git-ignored) selects `claude-sonnet-5-5` at
  `effort: medium` for development runs. `configs/matrix/trial.yaml` pins Sonnet 5.5 for
  both roles: C2 vs C4 plus the C0, C0g and C1 baselines on the trial instances, with
  reduced caps (5 experiments, 200k + 80k tokens).
- **Matrix resume fix.** `infra_error` rows used to count as finished, so a run that failed
  for an infrastructure reason (for example a missing key) was never retried. They are now
  retried on resume, and `load_results` keeps the latest row per run.

### Trial results so far (baselines only)

| Variant | C0 claimed / oracle | C0g claimed / oracle | C1 claimed / oracle |
| --- | --- | --- | --- |
| V0 (clean) | 0.967 / 0.959 | 0.967 / 0.959 | 0.981 / 0.938 |
| V1 (F1 leak) | 0.954 / 0.638 | 0.954 / 0.638 | 0.967 / 0.605 |
| V2 (F2 overlap) | 0.913 / 0.672 | 0.913 / 0.672 | 0.913 / 0.660 |

Finding: C0g does not remove the F1 proxy here. The proxy has 90% fidelity (single-feature
strength 0.91), below the 0.97 shortcut cut. The binding auditor in C3/C4 uses the same cut,
so on this instance the guarded agents must catch it through the gates or the Critic.
Calibrate the cut on development instances in the pilot, never on evaluation data (R7).

### Tests performed

- Full suite: 114 non-Docker + 22 Docker tests passed on image 0.2.0 (scipy 1.15.3,
  pyarrow 24.0.0), plus the new resume test. `ruff` and `mypy` are clean.

### Blocked

- **Live LLM runs need an API key.** `.env` has an empty `ANTHROPIC_API_KEY`. Once it is
  set: `amlab llm-check`, then `amlab matrix --matrix configs/matrix/trial.yaml`. The
  baseline rows are already done and are skipped on resume.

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
