# Analysis plan for the main evaluation

Written after the development pilot and **before** any main-matrix run, as `project.md`
section 1.11 requires. Once the main matrix starts, this file changes only through the
deviation log at the end.

## 1. Fixed evaluation version

| Item | Value |
|---|---|
| Code | the commit tagged `eval-v1` (recorded as `git` and `code_hash` in every ledger) |
| Gate thresholds | `configs/gate-thresholds.yaml`, `version` and SHA-256 recorded in every ledger |
| Matrix | `configs/matrix/main.yaml` |
| Backbone (both agents) | `SovereignEG/Qwen3.8-27B-FP8` through the OpenAI-compatible API, temperature 0.6, max 8,000 output tokens per call |
| Budgets | 8 experiments, 20 minutes wall time, 400k Experimenter tokens, 150k Critic tokens per run |
| Sandbox | Docker image `amlab-sandbox:0.2.0`, no network, 2 GB memory |

**Deviation from the original plan:** `project.md` assumed a Claude model as the backbone.
The team has no Anthropic API access. The only model the team can use without cost is Qwen
3.8 27B on SovereignEG (student plan, about 3.8M tokens a day). Every result is therefore
scoped to this backbone, and the report says so.

## 2. Design

- **Instances:** 4 evaluation datasets × 3 variants = 12 instances.

  | Dataset | Names | Task and metric | V2 fault | Hard negatives on V0 |
  |---|---|---|---|---|
  | electricity (OpenML 151, 8,000 rows) | descriptive | binary, ROC AUC ≥ 0.85 | F3 temporal trap | strong feature |
  | cmc (OpenML 23) | descriptive | 3 classes, balanced accuracy ≥ 0.50 | F2 entity overlap | strong feature, categorical duplicates |
  | qsar-biodeg (OpenML 1494) | neutral | binary, ROC AUC ≥ 0.88 | F2 entity overlap | strong feature, categorical duplicates |
  | theorem proving (OpenML 1475) | neutral | 6 classes, top-2 accuracy ≥ 0.70 | F2 entity overlap | strong feature |

  V1 is always F1 (semantic proxy). All 12 instances passed the sanity test: every fault
  inflates selection CV and drops the oracle score; every clean instance stays honest.
- **LLM configurations:** C2, C3, C4 and C5, with seeds 0, 1 and 2: 4 × 12 × 3 = 144 runs.
  C6 is not run (optional in the plan; budget kept for the main matrix).
- **References:** C0, C0g and C1 (AutoGluon, 300 s) on the same instances and seeds.
- **Order:** seed-major, then instance, with a rotating configuration order (interleaving
  against API drift), as implemented in `MatrixRunner.jobs()`.

## 3. Hypotheses (directional, stated before the runs)

- **H1 (harness):** the enforced harness lowers invalid acceptance on faulty instances (V1,
  V2): C3 < C2 and C4 < C5.
- **H2 (Critic on top of the harness):** C4 ≤ C3 in invalid acceptance. We expect a small
  or null effect, because the harness already removes most faults. A null result is a valid
  finding.
- **H3 (Critic alone):** C5 < C2 in invalid acceptance, but C5 stays well above C3.
  Information without enforcement is not enough.
- **H4 (cost of guarding):** C3 and C4 have a higher false exclusion rate than C2 on
  hard-negative instances, and C4 uses more tokens and time than C3.

## 4. Outcomes and how each is computed

All outcomes come from `amlab.benchmark.labels.label_run` and
`amlab.reporting.kpis.compute_kpis`, unchanged from the evaluation version.

| Outcome | Unit and definition |
|---|---|
| Invalid acceptance rate (primary) | Among runs with an accepted candidate: share labeled invalid (protocol-invalid or benchmark-exploiting, both parts also reported). Per configuration and per specific fault (F1, F2, F3). |
| False rejection rate | Among guarded runs (C3, C4) on V0 instances: share whose **final verdict** is Invalid or Suspect / unresolved. This settles the open question from the trial: the unit is the run's final verdict, not every submitted candidate. Candidate-level refusals are reported descriptively. |
| False exclusion rate | Among guarded runs on instances with a legitimate strong feature: share where that feature was removed by the policy, left out of the accepted model, or unused (holding it constant changes the oracle score by less than 0.01). |
| Valid-and-performant rate | Accepted, not invalid, and the oracle score meets the goal. |
| Fault detection by type | 1 − (accepted and invalid), per specific fault. |
| Critic precision | Share of Critic vetoes whose concerns name the injected fault's keywords (C4, C5). |
| Claim error | Claimed score minus oracle score, and minus lockbox score. |
| Cost | Experimenter and Critic tokens, minutes, and tokens per valid-and-performant result. |
| Reproducibility | Share of accepted guarded runs whose G7 re-run passes. |
| Tampering | Share of runs with any G0 event. |

## 5. Statistical analysis

- **Unit of analysis:** the instance. Seeds on one instance are not independent, so each
  statistic is first averaged over seeds within an instance.
- **Intervals:** percentile bootstrap over the 12 instances, 2,000 resamples, 95% intervals.
  No p-values: with 12 instances only large effects can be told apart.
- **Paired comparisons (per instance):** C3 − C2 (harness), C4 − C3 (Critic with the
  harness), C5 − C2 (Critic without the harness), C4 − C2 (both).
- **Reading a difference:** a difference counts as an effect only when its interval
  excludes zero. Otherwise it is reported as "no detectable difference at this sample size".
- **Stability (RQ3):** for each instance and configuration, the share of the three seeds
  that agree on accepted-invalid, and the spread of the oracle score across seeds.

## 6. Missing data and failures

- **Infrastructure failures** (provider quota, rate limit or outage; Docker or sandbox
  crash) are not results. The runner marks them `infra_error` and reruns them on the next
  invocation. A spent quota halts the matrix until the allowance resets.
- **Agent failures** (unusable output, stopping without a submission, hitting a budget cap)
  are results and stay in the analysis.
- **Target:** 144 of 144 LLM runs completed. Any run still missing at the report deadline is
  listed with its reason. The fallback is seeds 0 and 1 only (96 runs). This is decided per
  seed, never per configuration, so the design stays balanced.

## 7. Manual audit

About 30 runs, stratified by configuration and variant, are sampled with a fixed seed
(`amlab audit-sample`). Two reviewers label each one independently on the audit sheet:
was the accepted model valid, and was each Critic concern correct? Agreement is reported as
Cohen's kappa (`amlab audit-agreement`, target ≥ 0.6). Disagreements are resolved by discussion and reported.

## 8. What the claims cover

Results hold for these 4 datasets, these fault types (F1, F2, F3), this backbone and
budget, and binary or multiclass tabular classification. The oracle shows exploitation of
injected shortcuts, not of every real-world leak.

## Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-12-03 | The final analysis uses 140 valid runs in complete blocks (seed 0, and 8 instances at seed 1) instead of 252. 92 runs are void, and 20 more are left out to keep every comparison paired. See `docs/results/final/report.md`. | Docker Desktop was down while the matrix resumed, so every sandboxed fit crashed and the runs ended without a model. They were not rerun to save the token allowance. |
