# 4. System analysis and design

Diagrams are written in Mermaid, which GitHub renders in place. Every diagram reflects the
code in `src/amlab/` and `apps/dashboard/`; class and module names are the real ones.

## 4.1 Problem statement and objectives

**Problem.** An autonomous ML agent can write code, train a model and report a high score
while the model is invalid. The usual causes are a feature that leaks the target, the same
entity on both sides of a split, a random split on time-ordered data, preprocessing fitted on
all the data, overfitting to repeated validation, and tampering with the evaluation. The score
alone hides all of these.

**Goal.** Build a system where an LLM agent does the ML work but **cannot** produce an
accepted invalid model without the system noticing, and measure how much each safeguard
helps and costs.

**Design principle: validity by construction.** The agent never sees the lockbox or the
evaluator, runs only inside a sandbox, and has its metrics computed by someone else.
Deterministic gates decide; an LLM can never turn a Fail into a Pass.

## 4.2 Use case diagram

```mermaid
flowchart LR
    client([Client])
    researcher([Researcher])
    reviewer([Human reviewer])
    llm([LLM provider])

    subgraph amlab[amlab platform]
        uc1(Upload data and check health)
        uc2(Describe the goal and confirm the contract)
        uc3(Build a validated model)
        uc4(Approve or refuse a candidate)
        uc5(Explore results, what-if, batch scoring)
        uc6(Download the model package)
        uc7(Run one configuration)
        uc8(Run the evaluation matrix)
        uc9(Compute KPIs and report)
        uc10(Label sampled runs)
        uc11(Verify a ledger)
    end

    client --> uc1 & uc2 & uc3 & uc4 & uc5 & uc6
    researcher --> uc7 & uc8 & uc9 & uc11
    reviewer --> uc10
    uc3 -. includes .-> uc7
    uc7 --> llm
```

Use case descriptions: [03-requirements.md](03-requirements.md#33-use-cases).

## 4.3 Software architecture

**Style:** a layered, pipeline-and-gatekeeper architecture. One LangGraph state machine
drives two LLM agents; every other component is deterministic Python. The untrusted part
(agent-written code) runs in a separate sandbox process or container. The web app is a thin
FastAPI layer that starts CLI runs and reads their files.

```mermaid
flowchart TB
    subgraph UI[Presentation]
        web[Web app<br/>FastAPI + static JS<br/>client app / and research view /lab]
        cli[CLI<br/>amlab run, matrix, report]
    end

    subgraph Orchestration
        lg[LangGraph orchestrator<br/>decide → run / submit → finish]
        session[RunSession<br/>budgets, feature policy, approval]
    end

    subgraph Agents[LLM agents]
        exp[Experimenter]
        critic[Critic]
        llm[LLMClient → MeteredClient<br/>openai_compatible / anthropic / scripted]
    end

    subgraph Validity[Deterministic validity layer]
        split[SplitManager + Lockbox]
        audit[DataAuditor]
        harness[EvaluationHarness]
        gates[Gates G0-G8 + Gatekeeper]
        verify[VerificationRunner]
    end

    subgraph Exec[Untrusted execution]
        sandbox[SandboxExecutor<br/>Docker: no network, no lockbox,<br/>2 GB, non-root, audit hook]
    end

    subgraph Store[Storage]
        ledger[(Ledger<br/>append-only JSONL, hash chain)]
        files[(Run folder<br/>scorecard, cost report, client report)]
    end

    web --> cli
    cli --> lg
    lg --> session
    session --> exp & critic
    exp & critic --> llm
    llm --> provider([SovereignEG / Qwen 3.8 27B])
    session --> split & audit & harness & gates & verify
    harness --> sandbox
    verify --> harness
    session --> ledger
    gates --> files
    web --> files
```

**Authority order:** a Gatekeeper Fail beats a Critic veto, which beats a Gatekeeper Pass.

### Configurations under test

| Config | Experimenter | Auditor report | Enforced harness | Critic |
|---|---|---|---|---|
| C2 | Yes | Advice | No | No |
| C3 | Yes | Binding | Yes | No |
| C4 | Yes | Binding | Yes | Yes |
| C5 | Yes | Advice | No | Yes |
| C0, C0g, C1 | No LLM: fixed pipeline, fixed pipeline plus a one-feature filter, AutoGluon | | | |

The Critic is a switch: C3 is literally C4 with the Critic off.

## 4.4 Data design and data model

amlab has **no relational database**, by design. Every run's evidence is an append-only
JSON Lines ledger, where each entry stores the hash of the previous one. Altering any entry
breaks the chain, and `amlab verify-ledger` reports where. Results, scorecards and reports
are files derived from the ledger. The model below is the logical schema of those records.

### Entity-relationship diagram (logical)

```mermaid
erDiagram
    DATASET_MANIFEST ||--o{ INSTANCE : "built into"
    INSTANCE ||--|| ORACLE_SET : "has (hidden)"
    INSTANCE ||--o{ RUN : "evaluated by"
    GOAL_CONTRACT ||--o{ RUN : "drives"
    RUN ||--|{ LEDGER_ENTRY : "records"
    RUN ||--o{ EXPERIMENT : "tries"
    EXPERIMENT ||--o{ FOLD_SCORE : "scored on"
    EXPERIMENT ||--o| SUBMISSION : "may become"
    SUBMISSION ||--|{ GATE_RESULT : "checked by"
    SUBMISSION ||--o| CRITIC_REVIEW : "reviewed by"
    CRITIC_REVIEW ||--o{ VERIFICATION : "requests"
    RUN ||--o| VERDICT : "ends with"
    RUN ||--o| RESULT_ROW : "summarised as"

    DATASET_MANIFEST {
        string dataset_id PK
        string source
        string sha256
        string task
        string fault_spec
    }
    INSTANCE {
        string instance_id PK
        string dataset_id FK
        string variant "V0 V1 V2"
        string fault "F1 F2 F3"
    }
    GOAL_CONTRACT {
        string name PK
        string dataset
        string target
        string task
        string metric
        float success_threshold
        json constraints
        list unavailable_columns
        string group_column
        string time_column
    }
    RUN {
        string run_id PK
        string instance_id FK
        string config_id "C0..C5"
        int seed
        string code_hash
        string llm_fingerprint
    }
    LEDGER_ENTRY {
        int seq PK
        string run_id FK
        string ts
        string kind
        json payload
        string prev_hash
        string hash
    }
    EXPERIMENT {
        string experiment_id PK
        string run_id FK
        list features
        text pipeline_source
        string mode
    }
    FOLD_SCORE {
        string experiment_id FK
        int fold
        float score
    }
    SUBMISSION {
        string experiment_id FK
        float claimed_score
        string outcome
    }
    GATE_RESULT {
        string gate "G0..G8"
        string status "Pass Fail Suspect NA"
        string detail
    }
    CRITIC_REVIEW {
        bool veto
        list concerns
    }
    VERIFICATION {
        string check "ablation group-cv time-replay permutation"
        json result
    }
    VERDICT {
        string label
        float lockbox_score
    }
    RESULT_ROW {
        string run_id FK
        bool accepted
        bool invalid
        float claimed_score
        float oracle_score
        int tokens
    }
```

### Physical storage

| Store | Format | Location | Written by | Notes |
|---|---|---|---|---|
| Ledger | JSON Lines, one entry per line, SHA-256 chain | `runs/<run>/ledger.jsonl` | `amlab.ledger.Ledger` | Append-only; 20 entry kinds (`run_started`, `split_plan`, `audit_report`, `experiment`, `cv`, `submission`, `gate_table`, `critic_review`, `verification`, `lockbox`, `verdict`, `llm_call`, …) |
| Scorecard, cost report | JSON and Markdown | `runs/<run>/` | `amlab.reporting` | Derived from the ledger |
| Matrix results | JSON Lines, one row per run attempt | `runs/matrix/<name>/results.jsonl` | `MatrixRunner` | The latest row per run wins, so infrastructure errors are retried |
| Benchmark instances | CSV (selection, lockbox) + Parquet (oracle) + manifest | `benchmark-instances/` (git-ignored) | `amlab build-instances` | The oracle is never mounted in the sandbox |
| Client data and runs | CSV, JSON, zip | `data/client/`, `runs/client/` | Web app | Never used by the matrix |
| Configuration | YAML | `configs/` | People | Thresholds frozen at `eval-v1` |

**Normalisation.** Ledger payloads are deliberately denormalised: each entry is a complete,
self-describing event, so one file is enough to audit a run. Relational views (the results
table, the KPI tables) are rebuilt from the ledgers when needed.

## 4.5 Data flow diagrams

### Level 0 (context)

```mermaid
flowchart LR
    client([Client / Researcher]) -->|CSV, goal contract| amlab((amlab))
    amlab -->|model package, verdict, report| client
    amlab -->|prompts| llm([LLM provider])
    llm -->|specs, pipelines, reviews| amlab
    bench([Benchmark tooling]) -->|instances| amlab
    amlab -->|predictions on oracle set| bench
```

### Level 1 (one guarded run)

```mermaid
flowchart LR
    contract[/Goal contract/] --> P1[1. Split data]
    data[(CSV)] --> P1
    P1 -->|selection pool| P2[2. Audit]
    P1 -->|lockbox, held back| LB[(Lockbox)]
    P2 -->|audit report| P3[3. Experimenter decides]
    P3 -->|spec + pipeline| P4[4. Run in sandbox per fold]
    P4 -->|predictions only| P5[5. Score outside sandbox]
    P5 -->|CV scores| P3
    P3 -->|submit| P6[6. Gates + Critic]
    P6 -->|Fail: continue| P3
    P6 -->|accepted| P7[7. One-shot lockbox check]
    LB --> P7
    P7 --> P8[8. Verdict + scorecard]
    P1 & P2 & P3 & P4 & P5 & P6 & P7 & P8 --> L[(Ledger)]
```

## 4.6 Sequence diagrams

### A guarded run (C4)

```mermaid
sequenceDiagram
    autonumber
    participant O as LangGraph
    participant S as RunSession
    participant E as Experimenter (LLM)
    participant X as Sandbox
    participant H as Harness
    participant G as Gatekeeper
    participant C as Critic (LLM)
    participant L as Ledger

    O->>S: start (contract, budgets)
    S->>L: run_started, split_plan, audit_report
    loop until submit accepted or budget spent
        O->>E: decide(contract, audit, ledger summary)
        E-->>O: run experiment (spec + pipeline)
        O->>S: run_experiment(spec)
        S->>X: fit and predict per fold (no labels, no lockbox)
        X-->>H: predictions
        H->>L: experiment, cv
        O->>E: decide
        E-->>O: submit(experiment_id)
        O->>S: submit
        S->>G: gates G0-G5, G7, G8
        alt any Fail
            G->>L: gate_table (Fail)
            S-->>O: continue
        else no Fail
            S->>C: review packet (no agent reasoning)
            C-->>S: approve, veto or verification request
            S->>L: critic_review, submission
        end
    end
    S->>X: predict lockbox features once
    X-->>H: predictions
    H->>G: G6 lockbox gap (final)
    G->>L: lockbox, verdict, run_finished
```

### Client scores new data (web app)

```mermaid
sequenceDiagram
    participant U as Client (browser)
    participant W as FastAPI app
    participant A as amlab.client
    participant X as Sandbox

    U->>W: POST /api/client/runs/{key}/score (CSV)
    W->>A: score_rows(run_dir, rows)
    A->>A: check columns, coerce types
    A->>X: SandboxJob(task="predict")
    X-->>A: probabilities
    A-->>W: scored rows
    W-->>U: CSV with predictions
```

The app never unpickles the agent's model. It is agent-written code, so every prediction
runs inside the sandbox.

## 4.7 Activity diagram: from CSV to model

```mermaid
flowchart TD
    start([Start]) --> up[Upload CSV]
    up --> chk{Health check passes?<br/>≥ 2 columns, ≥ 20 rows, ≤ 50 MB}
    chk -- No --> err[Show the reason] --> up
    chk -- Yes --> goal[Describe the goal]
    goal --> draft[Rules draft the contract<br/>LLM refines if configured]
    draft --> edit{Client accepts?}
    edit -- No --> fix[Edit target, metric, blocked columns] --> edit
    edit -- Yes --> preset[Choose a preset]
    preset --> run[Run starts]
    run --> exp[Agent runs an experiment]
    exp --> sub{Agent submits?}
    sub -- No, budget left --> exp
    sub -- Yes --> gate{Any gate Fail?}
    gate -- Yes --> exp
    gate -- No --> appr{Approval on?}
    appr -- Yes --> ask{Person approves?}
    ask -- No --> exp
    ask -- Yes --> lock
    appr -- No --> lock[Lockbox check, once]
    sub -- No, budget spent --> none[No model accepted]
    lock --> res[Results page]
    res --> dl[Download package]
    dl --> stop([End])
    none --> stop
```

## 4.8 State diagrams

### A run

```mermaid
stateDiagram-v2
    [*] --> Running
    Running --> Finishing: candidate accepted
    Running --> Finishing: budget reached (experiments, time, tokens)
    Running --> Finishing: Experimenter stops
    Running --> InfraError: provider quota or outage
    Finishing --> Finished: lockbox check, verdict written
    InfraError --> [*]: retried on the next matrix call
    Finished --> [*]
```

### A candidate model

```mermaid
stateDiagram-v2
    [*] --> Trained: experiment scored
    Trained --> Submitted: Experimenter submits
    Submitted --> Rejected: any gate Fail
    Submitted --> UnderReview: no Fail (C4, C5)
    Submitted --> Accepted: no Fail (C3)
    UnderReview --> Accepted: Critic approves
    UnderReview --> Suspect: Critic veto
    Accepted --> Invalid: lockbox G6 Fail
    Accepted --> ValidPerformant: goal met
    Accepted --> ValidUnderperforming: goal not met
    Suspect --> [*]
    Rejected --> [*]
    Invalid --> [*]
    ValidPerformant --> [*]
    ValidUnderperforming --> [*]
```

## 4.9 Class diagram (core)

```mermaid
classDiagram
    class GoalContract {
        +str dataset
        +str target
        +TaskType task
        +MetricName metric
        +float success_threshold
        +Constraints constraints
        +list unavailable_columns
        +str group_column
        +str time_column
    }
    class ExperimentSpec {
        +str experiment_id
        +list features
        +str pipeline_source
        +SubmissionMode mode
    }
    class RunSession {
        +Ledger ledger
        +budget_reason()
        +run_experiment(spec)
        +submit(experiment_id)
    }
    class Experimenter {
        +decide(ctx) ExperimenterDecision
    }
    class Critic {
        +review(packet, final_round) CriticReview
    }
    class LLMClient {
        <<abstract>>
        +complete(system, messages) LLMResponse
    }
    class MeteredClient
    class OpenAICompatibleClient
    class AnthropicClient
    class SplitManager {
        +plan(data) SplitPlan
        +lockbox(data, plan) Lockbox
    }
    class Lockbox
    class DataAuditor {
        +audit(selection) AuditReport
    }
    class SandboxExecutor {
        +run(job) SandboxResult
    }
    class Backend {
        <<abstract>>
    }
    class DockerBackend
    class LocalProcessBackend
    class EvaluationHarness {
        +cross_validate() CVResult
        +fit_final() FinalModel
        +lockbox_check(model) LockboxResult
    }
    class GateResult {
        +str gate
        +GateStatus status
    }
    class Verdict {
        +VerdictLabel label
    }
    class VerificationRunner
    class Ledger {
        +append(kind, payload)
    }
    class MatrixRunner

    RunSession --> GoalContract
    RunSession --> Experimenter
    RunSession --> Critic
    RunSession --> EvaluationHarness
    RunSession --> Ledger
    RunSession --> VerificationRunner
    Experimenter --> LLMClient
    Critic --> LLMClient
    LLMClient <|-- MeteredClient
    LLMClient <|-- OpenAICompatibleClient
    LLMClient <|-- AnthropicClient
    EvaluationHarness --> SandboxExecutor
    EvaluationHarness --> SplitManager
    SplitManager --> Lockbox
    SandboxExecutor --> Backend
    Backend <|-- DockerBackend
    Backend <|-- LocalProcessBackend
    RunSession ..> ExperimentSpec
    RunSession ..> GateResult
    RunSession ..> Verdict
    RunSession ..> DataAuditor
    MatrixRunner ..> RunSession
```

## 4.10 UI/UX design

### Screens (wireframes)

The client app is a single page with hash routes. Each screen does one job.

```
┌───────────────────────────── 1. Data ─────────────────────────────┐
│ [ Drop a CSV here ]                                               │
│ Rows 7,043 · Columns 21 · Empty cells 0.2% · Duplicates 0         │
│ ┌ column ─────────┬ kind ──┬ mini chart ┬ warning ──────────────┐ │
│ │ customer_id     │ id-like│ ▁▁▁▁▁▁▁   │ Looks like an ID      │ │
│ │ tenure          │ number │ ▂▅▇▅▃▂▁   │                       │ │
│ └─────────────────┴────────┴───────────┴───────────────────────┘ │
│                                              [ Next: goal ▸ ]     │
├───────────────────────────── 2. Goal ─────────────────────────────┤
│ "Predict which customers will cancel next month"                  │
│ Target churned · Metric ROC AUC ≥ 0.80                            │
│ Blocked: cancel_reason_code (predicts the target on its own)      │
│          customer_id (ID-like)                                    │
│ Preset ( Best and safest | Fast and cheap | Must be explainable ) │
│                                              [ Start build ▸ ]    │
├───────────────────────────── 3. Live build ───────────────────────┤
│ Experiments ▂▄▆▇ (rejected in red)  │ Checks G0 ✓ G1 ✓ G2 … G8   │
│ Timeline: tried gradient boosting · check G4 flagged a column …  │
├───────────────────────────── 4. Results ──────────────────────────┤
│ Verdict: Valid and performant · Promised 0.84 · Real 0.83         │
│ Threshold ──●────  precision / recall · Importance ▇▆▃▂          │
│ What-if form · Score a new CSV · [ Download model ]              │
└───────────────────────────────────────────────────────────────────┘
```

A second view, `/lab`, is the research view: every ledger, its gate table, verdict and a
replay of the run.

### UI/UX guidelines

| Area | Choice |
|---|---|
| Principles | One job per screen; plain language (no gate codes shown to clients without their meaning); every number shown next to what it means; no dead ends: each error says what to do |
| Colour | Neutral greys with one blue accent; green for pass, red for fail, amber for suspect, always with a text label too, never colour alone |
| Typography | The system font stack (`-apple-system`, Segoe UI, Roboto); size-specific letter spacing; tabular numbers in tables |
| Motion | Short spring transitions, instant press feedback; all motion off under `prefers-reduced-motion` |
| Accessibility | Light and dark themes, `prefers-contrast` and `prefers-reduced-transparency` support, keyboard-reachable controls, works at phone width |
| Charts | Plain SVG (no chart library): columns, bars, lines, histogram, heatmap, with a shared tooltip |

## 4.11 Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Agents and orchestration | LangGraph; a provider-neutral `LLMClient` (OpenAI-compatible and Anthropic SDK providers) |
| LLM backbone (evaluation) | Qwen 3.8 27B (FP8) on SovereignEG, temperature 0.6 |
| Tracing | LangSmith (optional) |
| Data and ML | pandas, NumPy, scikit-learn, XGBoost, LightGBM; AutoGluon for reference C1 |
| Schemas | Pydantic v2 |
| Sandbox | Docker (`amlab-sandbox:0.2.0`) with a PEP 578 audit hook; local process backend for CI |
| Web | FastAPI, uvicorn, static HTML/CSS/JS with hand-written SVG charts |
| Storage | Append-only JSONL ledger; YAML configs; CSV and Parquet for instances |
| Quality | pytest, coverage, ruff, mypy, GitHub Actions |

## 4.12 Deployment diagram

```mermaid
flowchart LR
    subgraph laptop[Developer / operator machine]
        subgraph host[Host Python 3.12 venv]
            webapp[FastAPI web app<br/>127.0.0.1:8000]
            cliapp[amlab CLI<br/>orchestrator, agents, harness, gates]
            runs[(runs/ ledgers and results)]
        end
        subgraph docker[Docker Engine]
            sb[amlab-sandbox:0.2.0 container<br/>--network none, read-only input,<br/>2 GB, non-root, no capabilities]
        end
    end
    browser([Browser]) -->|HTTP, localhost only| webapp
    webapp --> cliapp
    cliapp -->|one container per job| sb
    cliapp --> runs
    cliapp -->|HTTPS| provider([SovereignEG API])
    ci([GitHub Actions]) -.->|lint, types, tests,<br/>sandbox image build| repo([GitHub repository])
```

## 4.13 Component diagram

```mermaid
flowchart TB
    cli[cli] --> runner[runner]
    cli --> orch[orchestration]
    cli --> reporting
    cli --> benchmark
    cli --> client
    runner --> orch
    runner --> baselines
    orch --> agents
    orch --> evaluation
    orch --> gates
    orch --> verification
    orch --> ledger
    orch -. stretch only .-> assist
    agents --> llm
    evaluation --> sandbox
    evaluation --> splits
    gates --> audit
    verification --> evaluation
    client --> sandbox
    dashboard[apps/dashboard] --> client
    dashboard --> ledger
    contracts[contracts: shared schemas] --- orch & agents & gates & evaluation
```

`assist` (routing, approval, notes, memory) and `client` are never used by the evaluated
configurations. `IntegrityMonitor` hashes the `evaluation`, `gates`, `splits` and `sandbox`
packages during a run, so a change to them is detected.

## 4.14 API documentation

The web app binds to `127.0.0.1` only. `AMLAB_DASHBOARD_READ_ONLY=1` turns every write
endpoint off.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` , `/lab` | Client app, research view |
| GET | `/health` | Liveness |
| GET | `/api/runs`, `/api/runs/{key}` | List ledgers; one run's gate table, verdict and replay |
| GET | `/api/client/datasets` | Uploaded datasets |
| POST | `/api/client/upload` | Upload a CSV (≤ 50 MB, ≥ 2 columns, ≥ 20 rows; never overwrites) |
| GET | `/api/client/datasets/{name}/profile` | Health check and per-column profile |
| POST | `/api/client/draft` | Draft a contract from a plain-language goal |
| POST | `/api/client/runs` | Start a run from a confirmed contract and preset |
| GET | `/api/client/runs` | The client's runs |
| GET | `/api/client/runs/{key}/live` | Live status: experiments, checks, timeline |
| GET | `/api/client/runs/{key}/report` | Results data (409 until the run finishes) |
| GET | `/api/client/runs/{key}/report.html` | Printable report |
| GET | `/api/client/runs/{key}/download` | Zip: model, code, `predict.py`, requirements, README, report |
| POST | `/api/client/runs/{key}/predict` | What-if prediction for up to 100 rows (sandboxed) |
| POST | `/api/client/runs/{key}/score` | Batch scoring of a CSV up to 100k rows (sandboxed) |
| POST | `/api/client/runs/{key}/rerun` | Rerun with the same or another preset |
| GET | `/api/client/console/{name}` | Run log |
| GET, POST | `/api/approvals` | Pending approvals; approve or refuse |

Example:

```http
POST /api/client/draft
{"dataset": "telecom-churn.csv", "prompt": "predict which customers will cancel"}

200 OK
{"draft": {"target": "churned", "metric": "roc_auc", "unavailable_columns": [...],
           "why": {...}},
 "target_report": {"classes": [...], "shortcuts": [...]},
 "presets": [...], "columns": [...], "supported": true}
```

The draft proposes; the client confirms every field before `POST /api/client/runs`.

## 4.15 Deployment strategy

- **Today:** a local install (Python venv plus Docker), one command per run, and the web
  app on localhost. This keeps agent-written code on a machine the user controls.
- **Pipeline:** GitHub Actions runs lint, type check and tests with the local sandbox on
  every push, builds the sandbox image and runs the Docker attack suite, and checks every
  benchmark fault.
- **Reproducibility:** pinned `requirements.lock`, a pinned sandbox image tag, pinned LLM
  configuration per matrix, and the code hash and threshold hash in every ledger.
- **Scaling:** runs are independent, so the matrix scales by workers. The real limit is
  the LLM provider (2 concurrent requests on the free plan). A hosted version would put
  the web app behind authentication, move each sandbox to an isolated worker, and keep the
  ledgers in object storage.
