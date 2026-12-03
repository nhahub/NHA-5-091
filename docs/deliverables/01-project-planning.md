# 1. Project planning and management

Full detail: [../project.md](../project.md) (v2.1). This page is the summary for review.

## 1.1 Project proposal

**Idea.** An LLM agent can run a whole tabular ML project on its own: profile the data,
write pipelines, train models and report a score. The risk is that the score is wrong, for
example because the model uses a column that leaks the answer, or because the data was split
so that the same customer appears in both training and test. Accuracy alone does not show
this. amlab is a platform where an **Experimenter** agent builds models, and **deterministic
software** decides whether a model is valid. An optional **Critic** agent reviews the
evidence. Validity comes from how the system is built, not from asking the agent to behave.

**Objectives.**

1. Take a tabular dataset and a goal contract to a validated model, within fixed experiment,
   time and token budgets.
2. Enforce validity with deterministic parts: split manager, data auditor, sandbox,
   evaluation harness, gates G0 to G8, and a hidden one-shot lockbox.
3. Treat the Critic as an experimental factor, not as an assumed safeguard.
4. Record every decision in an append-only, hash-chained ledger.
5. Build a fault-injection benchmark whose invalid models are known by construction.
6. Measure what each safeguard catches, misses and costs, against AutoGluon and fixed
   pipelines.

**Scope.** In scope: tabular CSV data, binary and multiclass classification (including top-k
goals), the two agents, nine gates, the benchmark, the evaluation matrix, a CLI and a web
app. Out of scope: images, text, deep learning, production monitoring and retraining.

**Research question.** Under a fixed model backbone and budget, how do an enforced validity
harness and an independent LLM Critic, separately and together, change how often the system
accepts an invalid model?

## 1.2 Project plan

The plan follows the DEPI milestones: design by 6 Nov, implementation by 30 Nov, and the
final presentation, testing and reports by 4 Dec 2026.

```mermaid
gantt
    title amlab project plan (2026)
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    tickInterval 1week
    section Plan
    Proposal and plan v1 to v2.1           :done, p1, 2026-10-30, 2026-11-27
    Design document                        :done, p2, 2026-10-30, 2026-11-06
    section Build
    Core platform (agents, sandbox, gates) :done, b1, 2026-11-07, 2026-11-27
    Docker sandbox and attack suite        :done, b2, 2026-11-20, 2026-11-27
    Live LLM runs and fixes                :done, b3, 2026-11-28, 2026-11-29
    Pilot, calibration, eval-v1 frozen     :done, b4, 2026-11-29, 2026-11-30
    Stretch features and client app        :done, b5, 2026-11-29, 2026-11-30
    section Evaluate
    Main matrix (144 LLM runs)             :done, e1, 2026-11-30, 2026-12-03
    Interim and final analysis             :done, e2, 2026-12-03, 2026-12-03
    section Deliver
    Documents, slides, infographic         :active, d1, 2026-12-03, 2026-12-04
    Final presentation                     :milestone, d2, 2026-12-04, 0d
```

| Milestone | Planned | Actual | Deliverable |
|---|---|---|---|
| Design | 6 Nov | 6 Nov | Project plan v2.0, architecture, requirements |
| End-to-end guarded run | 13 Nov | 27 Nov | Core platform, 9 gates, scripted runs |
| Evaluation version fixed | 20 Nov | 30 Nov | Tag `eval-v1`, thresholds calibrated on the pilot |
| Implementation | 30 Nov | 30 Nov | Platform, client app, 183 tests |
| Main matrix | 27 Nov | 3 Dec | 252 runs; 140 valid runs analysed (sandbox down during the resume) |
| Final presentation | 4 Dec | 4 Dec | Slides, infographic, documents |

**Why the build slipped from 13 to 27 November.** The free LLM backbone (Qwen 3.8 27B on
SovereignEG) only became available late, and its daily token allowance and 2-request
concurrency limit set the pace of every live run. The plan's cut order (section 2 of the
project plan) was applied: C6 was dropped, and the matrix runs seed by seed so a shortfall
can be cut by seed.

**Resources.**

- People: five members (below), with a mentor review at the end of each phase.
- Compute: team laptops with Docker.
- LLM: the SovereignEG student plan, about 3.8M tokens a day, 2 concurrent requests.
- Software: GitHub and GitHub Actions, Docker, LangGraph, LangSmith (free tier), AutoGluon.
- Data: public OpenML datasets only.

## 1.3 Task assignment and roles

Each workstream has a lead and a backup, so nobody is a single point of failure.

| Workstream | Lead / backup | Owns |
|---|---|---|
| A. Agents | Abdelrahman / Ahmed | LangGraph orchestration, Experimenter, Critic, prompts, budgets, web app |
| B. Sandbox and evaluation | Seifeldin / Hazem | Docker sandbox, evaluation harness, gates G0 and G7, attack suite |
| C. Validity system | Menna / Ahmed | Split manager, data auditor, gates G1 to G6, gatekeeper, verification runner |
| D. Benchmark | Seifeldin / Abdelrahman | Datasets, fault injectors, oracle sets, hard negatives |
| E. Baselines and evaluation | Hazem / Menna | C0, C0g and C1, matrix runner, statistics, report, presentation |

Separation of duties: the member who builds the fault injectors does not build the
detectors, and a second member reviews the evaluation scripts.

## 1.4 Risk assessment and mitigation

The ten risks that mattered most, with what actually happened.

| ID | Risk | L / I | Mitigation | Outcome |
|---|---|---|---|---|
| R1 | LLM cost or time exceeds budget | High / High | Token caps per run, pilot first, fallback to 2 seeds | Happened: the daily quota halted the matrix, and it resumed where it stopped |
| R3 | Sandbox too slow to build | Medium / High | Early prototype, local backend for CI | Docker sandbox done and tested |
| R4 | Agent cannot write valid pipelines | Medium / High | Helper templates, failures counted as outcomes | Agent failures recorded as results |
| R5 | Fault injection or oracle errors | Medium / High | Sanity test per fault, two-reviewer audit | A type bug in the oracle was found and fixed; all 12 instances pass |
| R6 | Benchmark too easy | Medium / Medium | Hard negatives, C0g check | C0g catches 18.8%, far below the 90% limit |
| R7 | Overfitting to evaluation data | Medium / High | Development / evaluation split, frozen `eval-v1`, written analysis plan | Thresholds calibrated on development data only |
| R8 | Critic adds no value | High / Low | Treat it as an open question | Happened: no detectable gain on top of the harness, at about 2.9 times C3's tokens |
| R9 | Weak statistical power | High / Medium | Intervals, per-instance analysis | Only large effects are claimed |
| R11 | Unsafe generated code | Medium / High | Docker, no network, audit hook, attack suite | Zero escapes in the attack suite |
| R12 | Provider outages | Medium / Medium | Provider abstraction, quota failures retried, not scored | Quota outages are rerun. A Docker outage was recorded as completed runs; those 92 runs are void and left out |

The full register (R1 to R16) is in section 4 of [../project.md](../project.md).

## 1.5 Key performance indicators

| KPI | Target | Status (final, 140 valid runs) |
|---|---|---|
| Invalid acceptance on faulty instances | Reported per configuration | C2 1.00, C3 0.44, C4 0.38, C5 0.88 |
| Harness effect (C3 − C2) | Reported with interval | −0.56 [−0.88, −0.25] |
| C0g catch rate | Below 90% | 18.8% |
| Sandbox escapes in the attack suite | Zero | Zero |
| Reproducibility of accepted guarded runs | At least 95% | 100% |
| Ledger completeness | 100% of runs | Every run writes a hash-chained ledger; `amlab verify-ledger` checks it |
| Test coverage on harness and gates | At least 80% | 91% overall |
| CI | Main green, every PR reviewed | Lint, type check and tests pass locally; the PR into `main` is not open yet |
| Matrix completion | 144 of 144 LLM runs | All ran; 80 of 144 valid and used (seed 0, and seed 1 on 8 instances) |
| Manual audit agreement | Cohen's kappa ≥ 0.6 | Sheets ready, not yet labelled |

Results: [../results/final/report.md](../results/final/report.md) (interim seed 0 cut: [../results/interim/report.md](../results/interim/report.md)).
