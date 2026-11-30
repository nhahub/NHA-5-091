# File Structure

This file is the only place the full tree is maintained.

```
.
├─ README.md
├─ CONTRIBUTING.md
├─ .gitignore
├─ PROGRESS.md               # implementation log
├─ pyproject.toml
├─ requirements.lock         # pinned environment (pip freeze of the reference venv)
├─ .env.example
├─ configs/
│  ├─ llm.yaml                 # provider, model, effort/temperature per role
│  ├─ budgets.yaml             # iterations, wall time, tokens
│  ├─ gate-thresholds.yaml     # fixed after the pilot
│  ├─ contracts/               # example goal contracts
│  └─ matrix/                  # run matrix definitions (pinned LLM per role)
├─ data/
│  ├─ README.md
│  └─ manifests/{dev,eval}/    # dataset id, hash, schema, fault spec
├─ docker/
│  ├─ dev.Dockerfile
│  ├─ sandbox.Dockerfile
│  └─ compose.yaml
├─ docs/
│  ├─ project.md
│  ├─ requirements.md
│  ├─ simplified-requirements.md
│  ├─ arch.md
│  ├─ file-structure.md
│  └─ archive/
│     └─ project-v1.md         # superseded v1.0, reference only
├─ src/amlab/
│  ├─ settings.py              # .env loading, config files, code and commit hash
│  ├─ contracts/               # GoalContract, ExperimentSpec, GateResult, Verdict, AuditReport
│  ├─ llm/                     # provider-neutral LLM interface, providers, registry, metering
│  ├─ ledger/
│  ├─ orchestration/           # LangGraph graph, state, budgets
│  ├─ agents/
│  │  ├─ experimenter.py
│  │  ├─ critic.py
│  │  └─ prompts/
│  ├─ audit/
│  ├─ splits/
│  ├─ sandbox/                 # executor, backends (docker, local), standalone runner.py
│  ├─ evaluation/
│  ├─ gates/                   # code scan, G0-G8 checks, gatekeeper
│  ├─ verification/
│  ├─ reporting/
│  ├─ benchmark/               # datasets, injectors, instances, sanity test, labels
│  ├─ assist/                  # stretch, interactive runs only: routing, approval, notes, memory
│  ├─ client/                  # client app backend: data health, goal drafting, results page,
│  │                           #   sandboxed scoring, model package (never used by the matrix)
│  ├─ baselines/               # C0, C1, C0g
│  ├─ runner/
│  └─ cli/
├─ apps/dashboard/             # FastAPI app: client app (/) and research view of ledgers (/lab)
├─ tests/
│  ├─ unit/
│  ├─ integration/
│  ├─ security/                # scripted tampering attack suite
│  ├─ benchmark/               # injector sanity and manifest tests
│  └─ fixtures/
├─ scripts/
└─ .github/
   ├─ workflows/
   ├─ PULL_REQUEST_TEMPLATE.md
   └─ ISSUE_TEMPLATE/
```

## Rules

- One package per component. Shared schemas live only in `contracts/`.
- `apps/dashboard/` stays outside `src/amlab/` so it cannot affect the fixed
  evaluation version.
- `configs/gate-thresholds.yaml` is fixed before the main evaluation.
- Tests mirror the source layout.

## Ownership

| Workstream | Paths |
| --- | --- |
| A. Agents | `src/amlab/agents/`, `src/amlab/llm/`, `src/amlab/orchestration/`, `apps/dashboard/` |
| B. Sandbox and evaluation | `src/amlab/sandbox/`, `src/amlab/evaluation/`, `tests/security/` |
| C. Validity | `src/amlab/splits/`, `src/amlab/audit/`, `src/amlab/gates/`, `src/amlab/verification/` |
| D. Benchmark | `src/amlab/benchmark/`, `data/manifests/` |
| E. Baselines and evaluation | `src/amlab/baselines/`, `src/amlab/runner/`, `src/amlab/reporting/` |
| Shared | `src/amlab/contracts/`, `src/amlab/ledger/`, `src/amlab/settings.py`, `docs/`, `configs/`, `.github/` |

## Data policy

- Never commit raw datasets, lockbox files, oracle files, API keys, or raw run
  outputs.
- Commit manifests, hashes and schemas only.
- Lockbox and oracle live outside the repository. Only benchmark tooling has
  read access to the oracle.
- Run artifacts go to an ignored `runs/` directory, not to git.
- Built benchmark instances go to an ignored `benchmark-instances/` directory.

## Naming

- Files and directories: lowercase with hyphens for docs, snake_case for Python.
- Docs stay ASCII in file names.
