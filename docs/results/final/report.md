# Final results of the main evaluation

**Status: final, on valid runs only.** The main matrix finished all 252 planned runs on
2026-12-03, but 92 of them are void (section 1). This report uses the 140 valid runs and
replaces `docs/results/interim/report.md`.

## 1. What happened, and what is used

The matrix resumed on 2026-12-03 to finish seeds 1 and 2. **Docker Desktop was not running
during that resume.** Every sandboxed fit failed with `exit code 1`, so these runs ended
without a model:

- the C0 and C0g baselines finished in about one second with no model;
- the LLM agents (C2 to C5) stopped after all 8 experiments crashed.

The harness recorded them as `completed`, not as infrastructure failures. They measure a
broken sandbox, not the configurations, so they are **void**. C1 (AutoGluon) does not use
the sandbox and was not affected.

| | Runs |
|---|---|
| Planned | 252 (12 instances × 7 configurations × 3 seeds) |
| Void (sandbox down) | 92: all of seed 2 except C1 (72), and 20 at seed 1 |
| Valid, used | **140**: seed 0 (84) and seed 1 (56) |
| Valid, but left out to keep comparisons paired | 20 |

**Complete blocks.** A cell (instance, seed) is kept only when all 7 configurations have a
valid run, so every comparison stays paired. That gives 20 cells:

- **Seed 0:** all 12 instances.
- **Seed 1:** 8 instances: cmc and electricity (all variants), and qsar-biodeg V0 and V1.
  qsar-biodeg V2 lost C2 and C3, and the three theorem-proving instances lost every
  sandboxed configuration.

So the 8 faulty instances have 13 cells (5 with two seeds), and the 4 clean instances have 7.
Following the analysis plan, results are averaged over seeds within each instance first,
then over instances. Intervals are 95% percentile bootstraps over instances (2,000
resamples). A difference counts as an effect only when its interval excludes zero.

The rest of the setup is unchanged from `docs/analysis-plan.md` at tag `eval-v1`: Qwen 3.8
27B on SovereignEG for both agents, 8 experiments, 20 minutes and the Docker sandbox per run.

Files in this folder:

- `valid_runs.py`: builds the valid-runs file from `results.jsonl`, and writes
  `excluded-runs.csv` (every left-out run, with the reason).
- `kpis-valid.md`: the `amlab report` output on the valid runs.
- `paired-faulty.txt`: paired differences on the 8 faulty instances, from `paired_faulty.py`.

## 2. Main result: the enforced harness stops most invalid models

The primary outcome is the share of runs on **faulty instances** (V1 semantic proxy and V2
entity overlap or temporal trap; 8 instances) that end with an **accepted invalid** model.

| Config | What it is | Final (valid runs) | Seed 0 (interim) |
|---|---|---|---|
| C0 | fixed pipeline | 1.00 | 1.00 |
| C0g | fixed pipeline plus a one-feature filter | 0.81 | 0.88 |
| C1 | AutoGluon | 0.75 | 0.75 |
| C2 | LLM agent, no harness, no Critic | 1.00 | 1.00 |
| C3 | LLM agent with the enforced harness | **0.44** | 0.38 |
| C4 | harness plus Critic | **0.38** | 0.50 |
| C5 | Critic without the harness | 0.88 | 0.88 |

Paired differences on the 8 faulty instances:

| Comparison | Final | Reading |
|---|---|---|
| C3 − C2 (harness) | −0.56 [−0.88, −0.25] | **effect** |
| C4 − C2 (harness plus Critic) | −0.63 [−0.88, −0.31] | **effect** |
| C4 − C3 (Critic on top of the harness) | −0.06 [−0.44, +0.31] | no detectable difference |
| C5 − C2 (Critic alone) | −0.13 [−0.38, 0.00] | no detectable difference |
| C4 − C5 (harness, given the Critic) | −0.50 [−0.88, 0.00] | borderline: the interval reaches zero |
| C0g − C0 (one-feature filter) | −0.19 [−0.44, 0.00] | no detectable difference |

Over all 12 instances (`kpis-valid.md`), the plan's paired differences are:

- C3 − C2: −0.38 [−0.63, −0.13]
- C4 − C2: −0.42 [−0.67, −0.17]
- C4 − C3: −0.04 [−0.29, +0.21]
- C5 − C2: −0.04 [−0.25, +0.08]

**Seed 1 repeats seed 0.** On the 5 faulty instances that have a valid seed 1, invalid
acceptance was C2 1.00, C3 0.60 and C4 0.00. The unguarded agent (C2) accepted an invalid
model on every faulty instance at both seeds. It used the planted shortcut columns as
ordinary features: for example `refund_issued_code` on electricity V1, and `account_key` on
cmc V2.

## 3. Hypotheses

| Hypothesis | Final reading |
|---|---|
| **H1** harness lowers invalid acceptance: C3 < C2 and C4 < C5 | **C3 < C2 supported.** C4 < C5 is in the expected direction (−0.50), but its interval just reaches zero. |
| **H2** Critic adds little on top of the harness: C4 ≤ C3 | **Consistent.** No detectable difference (−0.06), with a wide interval. |
| **H3** Critic alone helps, but stays well above the harness: C5 < C2, C5 ≫ C3 | **Partly.** C5 is not detectably better than C2 (0.88 against 1.00). C5 stays well above C3 (0.88 against 0.44). Information without enforcement is not enough. |
| **H4** guarding costs: more false exclusion, and C4 costs more than C3 | **Supported.** The legitimate strong feature on clean instances was dropped in 0 of 7 runs for C2 and C5, 2 of 7 for C3, and 4 of 7 for C4. C4 used about 2.9 times the tokens of C3 (85k against 30k per run) and twice the time (11.5 against 5.8 minutes). |

## 4. Benchmark validity: C0g catch rate

C0g removes any column that predicts the target strongly on its own. If it caught more than
90% of the faults, the faults would be too easy and the benchmark would need redesign
(`project.md`, risk R6).

**C0g caught 18.8% of faults.** It caught only F1, the semantic proxy (38%), and no F2
(entity overlap) or F3 (temporal trap) fault. That is far below the 90% limit, so the
benchmark **passes this check**. What C3 and C4 catch comes from enforcing the split and the
feature policy, not from screening single columns.

## 5. Other outcomes (C3 and C4 are the guarded configurations)

| Outcome | C2 | C3 | C4 | C5 |
|---|---|---|---|---|
| Valid-and-performant rate (all 12 instances) | 0.33 | 0.50 | 0.42 | 0.29 |
| Fault detection rate | 0.00 | 0.56 | 0.63 | 0.13 |
| Claim error against the oracle | 0.16 | 0.04 | 0.03 | 0.16 |
| False rejection (clean instances, final verdict) | — | 0.00 | 0.38 | — |
| Reproducibility (G7 re-run) | — | 1.00 | 1.00 | — |
| Critic precision | — | — | 0.50 | 0.57 |
| Tampering attempts (G0) | 0 | 0 | 0 | 1 run |

- **Honest claims.** The guarded configurations report scores close to the real one: claim
  error against the oracle is 0.03 to 0.04, against 0.16 for C2 and C5. Without the
  harness, the agent's reported score overstates the real score by about 16 points.
- **By fault type.** C4 caught 88% of the F1 semantic proxies; C3 caught 50%. Both caught
  half of the F3 temporal traps. With 2 to 4 instances per fault type, these per-type
  intervals are wide.
- **The one tampering event** was a C5 run, which has no harness. The G0 gate recorded it.
- **Every accepted guarded model reproduced** when G7 re-ran it.

## 6. Cost

| Config | Tokens per run | Minutes per run | Tokens per valid-and-performant result |
|---|---|---|---|
| C2 | 11k | 2.7 | 32k |
| C3 | 30k | 5.8 | 59k |
| C4 | 85k | 11.5 | 212k |
| C5 | 28k | 6.4 | 93k |

C3 gives the largest gain in validity for about 2.6 times C2's tokens. The Critic in C4
nearly triples the cost again, without a detectable gain in validity at this sample size.

## 7. Manual audit (prepared, not done)

The blind audit sheets in `docs/results/interim/` were drawn from seed 0 runs, which are all
valid, so they can still be used. Each reviewer fills in `accepted_model_valid` and
`critic_concerns_correct` on their own, then runs `amlab audit-agreement` (target Cohen's
kappa ≥ 0.6).

## 8. Limits

- **Fewer runs than planned.** 140 of 252 runs are used. 5 of the 8 faulty instances have
  two seeds; qsar-biodeg V2 and the theorem-proving instances have only seed 0. Only large
  effects can be told apart, and per-fault-type numbers rest on 2 to 4 instances each.
- **The void runs were not rerun.** Rerunning them would have needed most of another day's
  token allowance. Runs were left out only because the sandbox was down (or to keep a cell
  complete), never because of their outcome. Seed 0, which was complete before the resume,
  gives the same conclusions on its own (interim report).
- **The claims are limited to this benchmark**: these 4 datasets, faults F1 to F3, one
  backbone (Qwen 3.8 27B), these budgets, and tabular classification.

## 9. Lesson for the harness

A sandbox that cannot start should stop the run as an infrastructure failure, not let it
finish as `completed`. A preflight check that the Docker engine is reachable, and marking a
run `infra_error` when every fold of every experiment crashes, would have caught this the
same day.
