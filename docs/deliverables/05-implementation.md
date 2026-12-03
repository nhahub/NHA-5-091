# 5. Implementation

Installation, configuration and the execution guide are in the [main README](../../README.md).
The code map is [../file-structure.md](../file-structure.md).

## 5.1 Source code

| Guideline | How the code meets it |
|---|---|
| Structured, commented code | One package per architecture component under `src/amlab/` (`agents`, `splits`, `audit`, `sandbox`, `evaluation`, `gates`, `verification`, `ledger`, `reporting`, `benchmark`, `baselines`, `runner`, `cli`). Every module starts with a docstring stating its role and its invariants |
| Standards and naming | PEP 8 enforced by `ruff`; full type hints checked by `mypy`; snake_case modules, PascalCase classes; one shared schema package (`contracts/`, Pydantic v2) so no two components define the same structure twice |
| Modularity and reuse | Agents depend only on the abstract `LLMClient`; a new provider is one class plus `register_provider`. The sandbox has two interchangeable backends (`DockerBackend`, `LocalProcessBackend`) behind `Backend`. The Critic is a switch, so C3 and C4 share all code |
| Security | Agent code is untrusted: it runs only in the sandbox (no network, read-only input, no lockbox, memory and CPU caps, non-root, PEP 578 audit hook). The host never unpickles agent output. API keys come from environment variables only and are never written to config or ledgers. Tests strip every key variable from the environment |
| Error handling | Typed errors (`LLMUnavailable`, `TokenBudgetExceeded`, `LockboxAlreadyRead`, `SplitError`, `AgentOutputError`, …). Provider outages and quota limits become infrastructure errors that are retried, never scored. Invalid contracts are rejected before a run starts. Every agent error is written to the ledger |

## 5.2 Version control and collaboration

- **Repository:** GitHub, `nhahub/NHA-5-091`.
- **Branching:** feature branching. `main` holds released work; work happens on
  `feat/…`, `fix/…` and `docs/…` branches, merged by pull request after review.
- **Commits:** Conventional Commits (`feat(client): …`, `fix(runner): …`,
  `docs(progress): …`), each describing what changed and why. The implementation log
  [PROGRESS.md](../../PROGRESS.md) records every change with its tests.
- **Pull requests:** each describes what changed, why, and what a reviewer should check;
  contribution rules are in [CONTRIBUTING.md](../../CONTRIBUTING.md).
- **Evaluation version:** the tag `eval-v1` freezes the evaluated code and thresholds. The
  matrix runs from a separate checkout at that tag, so later work cannot change it.

## 5.3 CI/CD

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | Steps |
|---|---|
| Test | Install, `ruff check`, `mypy`, unit, integration and security tests with the local sandbox, coverage on harness and gates (target 80%) |
| Sandbox | Build `amlab-sandbox:0.2.0` and run the Docker smoke tests and attack suite (`pytest -m docker`) |
| Benchmark | Build the development instances and check that every injected fault inflates CV and drops the oracle score |

## 5.4 Deployment and execution

| Item | Where |
|---|---|
| Installation steps | README, "Install" |
| System requirements | Python 3.12, Docker (for evaluation), about 4 GB RAM; AutoGluon optional |
| Configuration | `.env` from `.env.example` (provider, model, key variable name); `configs/llm.yaml`, `configs/budgets.yaml`, `configs/gate-thresholds.yaml` |
| Execution guide | README: `amlab run`, `amlab matrix`, `amlab report`, and the web app with `uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000` |
| API documentation | [04-system-design.md, section 4.14](04-system-design.md#414-api-documentation) |
| Packaged output | Each client run produces a downloadable zip: the model, its code, a standalone `predict.py`, `requirements.txt`, a README and a printable report |
| Deployment | Local only by design (agent code runs on a machine the user controls); see [section 4.15](04-system-design.md#415-deployment-strategy) |
