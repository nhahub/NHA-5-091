# 3. Requirements gathering

The testable requirement list is [../requirements.md](../requirements.md) (FR-1 to FR-14,
NFR-1 to NFR-8). This page adds the stakeholders, user stories and use cases behind it.

## 3.1 Stakeholder analysis

| Stakeholder | Interest | Needs from the system | Influence |
|---|---|---|---|
| Data scientist or analyst (client) | A model for their CSV without hand-building pipelines | Plain-language goal, honest score, a model they can download and run | High |
| ML researcher (our team, the course) | Whether guards reduce invalid models, and at what cost | Controlled configurations, oracle labels, reproducible runs, statistics with intervals | High |
| Benchmark owner | Faults that are real but not trivially detectable | Secret injector parameters, sanity tests, hidden instance metadata | Medium |
| Human reviewer | Spot-check the automatic labels | Blind audit sheets, run evidence, an agreement statistic | Medium |
| Mentor and DEPI | A complete, well-engineered project | Documents, tests, CI, a clear demo | High |
| LLM provider (SovereignEG) | Fair use of the free plan | At most 2 concurrent requests, daily token cap respected | Low |

## 3.2 User stories

| ID | As a… | I want to… | So that… | Requirement |
|---|---|---|---|---|
| US-1 | client | upload a CSV and see a health check | I know about gaps, IDs and duplicates before training | Client app |
| US-2 | client | describe what to predict in plain words | I do not have to write a contract by hand | FR-1, client app |
| US-3 | client | see which columns will be blocked and why | I can correct a wrong block before the run | FR-3, FR-7 (G4) |
| US-4 | client | watch experiments and checks while the model is built | I trust what is happening | FR-14 |
| US-5 | client | see the promised score next to the real score on hidden rows | I know the model was not overfitted | FR-2, FR-6 |
| US-6 | client | download the model with a script that runs it | I can use it outside the platform | Client app |
| US-7 | researcher | run C2 to C5 and the references on the same instances and seeds | the comparison is fair | FR-13, FR-14 |
| US-8 | researcher | know whether each accepted model is truly invalid | the primary metric has ground truth | FR-12 |
| US-9 | researcher | replay any run from its ledger | results can be audited after the fact | FR-11 |
| US-10 | benchmark owner | check that every injected fault inflates CV and drops the oracle score | no fault is a dud | FR-12 |
| US-11 | reviewer | label sampled runs without seeing the automatic label | agreement is not biased | Audit sheets |
| US-12 | operator | stop and resume the matrix when the quota runs out | a quota limit never corrupts results | FR-14 |

## 3.3 Use cases

| ID | Use case | Actor | Main flow | Alternative flows |
|---|---|---|---|---|
| UC-1 | Build a validated model | Client | Upload CSV → draft goal → confirm → live build → results → download | Draft rejected by the client and edited; run fails a gate and the agent tries again; no valid candidate within budget |
| UC-2 | Score new data | Client | Open results → upload a CSV → the sandbox predicts → download the scores | Missing columns are reported by name |
| UC-3 | Run one configuration | Researcher | `amlab run --config C4 --contract …` → ledger, scorecard, cost report | Token, time or experiment cap reached; provider outage marks an infrastructure error |
| UC-4 | Run the evaluation matrix | Researcher | `amlab matrix --matrix main.yaml` → results file | Quota spent: the matrix halts and resumes on the next call |
| UC-5 | Analyse results | Researcher | `amlab report` → KPIs, intervals, paired differences | — |
| UC-6 | Audit runs | Two reviewers | `amlab audit-sample` → each fills a blind sheet → `amlab audit-agreement` | Disagreements resolved by discussion |
| UC-7 | Approve a risky step | Client | Run with approval on → the approval sheet shows the evidence → approve or refuse | No answer in time counts as a refusal and ends the run |
| UC-8 | Verify a ledger | Anyone | `amlab verify-ledger` → the hash chain is intact or the broken entry is named | — |

## 3.4 Functional requirements (summary)

| ID | Requirement |
|---|---|
| FR-1 | A typed goal contract (dataset, target, task, metric, threshold, constraints, unavailable columns, group and time columns). Invalid contracts are rejected before a run |
| FR-2 | A split manager that groups duplicates, honours group and time columns, and holds a lockbox read once at the end |
| FR-3 | A data auditor that profiles the selection pool only |
| FR-4 | A constrained pipeline interface: preprocessing is fitted inside training folds by construction |
| FR-5 | A sandbox: fresh process per fold, no network, no lockbox, resource caps, predictions only |
| FR-6 | An evaluation harness that computes every metric outside the sandbox and enforces budgets |
| FR-7 | Gates G0 to G8 and a gatekeeper that no agent can override |
| FR-8 | An Experimenter agent that writes specs and pipelines and chooses run, submit or stop |
| FR-9 | A read-only Critic agent that can veto and request verification |
| FR-10 | A verification runner limited to a fixed menu of checks |
| FR-11 | An append-only, hash-chained JSONL ledger for every run |
| FR-12 | A fault-injection benchmark with oracle sets and hard negatives |
| FR-13 | Reference configurations C0, C0g and C1 with no LLM |
| FR-14 | A matrix runner, KPI report, scorecard and web app |

## 3.5 Non-functional requirements

| Category | ID | Requirement | Target |
|---|---|---|---|
| Security | NFR-1 | Sandbox and lockbox isolation | Zero escapes in the attack suite |
| Security | — | No secrets in the repository, config or ledger | API keys read from environment variables only |
| Reliability | NFR-2 | Budget enforcement | 100% of runs stop at their cap |
| Reliability | NFR-3 | Reproducibility | At least 95% of accepted runs re-run within tolerance |
| Reliability | NFR-4 | Ledger completeness | 100% of runs |
| Observability | NFR-5 | Trace coverage | 100% of LLM calls metered; LangSmith tracing when enabled |
| Maintainability | NFR-6 | Test coverage | At least 80% on harness and gates |
| Maintainability | NFR-7 | CI health | Lint, type check and tests on every push |
| Reproducibility | NFR-8 | Pinned environment | Dependencies, sandbox image and LLM backbone pinned |
| Performance | — | Run time | Each LLM run capped at 20 minutes and 8 experiments |
| Usability | — | Client app | Plain-language text, light and dark mode, works at phone width, reduced-motion support |
