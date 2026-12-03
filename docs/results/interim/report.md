# Interim results of the main evaluation

**Status: interim.** The main matrix stopped on 2026-11-30 when the daily SovereignEG
allowance ran out, and it has not been resumed yet. This report covers what exists. Every
number may change when the remaining runs finish, and the final report replaces this one.

## 1. What was run

| | Done | Planned |
|---|---|---|
| LLM runs (C2, C3, C4, C5) | 82 | 144 |
| Reference runs (C0, C0g, C1) | 63 | 108 |
| Infrastructure failures (quota), to be rerun | 2 (qsar-biodeg V2, C2 and C3, seed 1) | — |

The matrix runs seed by seed. **Seed 0 is complete** for every configuration on all 12
instances (84 runs). Seed 1 has 8 or 9 of 12 instances per configuration, and seed 2 has
not started.

The analysis plan (section 6) allows a shortfall to be cut by seed, never by
configuration. So the **primary analysis here uses seed 0 only**, which is fully balanced.
A sensitivity analysis uses every completed run (145), averaged over seeds within each
instance as the plan requires. When the two disagree, the text says so.

Everything else follows `docs/analysis-plan.md` at tag `eval-v1`: Qwen 3.8 27B on
SovereignEG as the backbone for both agents, 8 experiments, 20 minutes and the Docker
sandbox per run. Intervals are 95% percentile bootstraps over instances (2,000 resamples).
A difference counts as an effect only when its interval excludes zero.

Files in this folder:

- `kpis-seed0.md` and `kpis-all-completed.md`: the `amlab report` output.
- `paired-faulty.txt`: paired differences on the 8 faulty instances. It is produced by
  `paired_faulty.py` from the same results.
- `audit-reviewer-a.csv` and `audit-reviewer-b.csv`: the blind audit sheets.

## 2. Main result: the enforced harness stops most invalid models

The primary outcome is the share of runs on **faulty instances** (V1 semantic proxy and V2
entity overlap or temporal trap; 8 instances) that end with an **accepted invalid** model.

| Config | What it is | Seed 0 | All completed |
|---|---|---|---|
| C0 | fixed pipeline | 1.00 | 1.00 |
| C0g | fixed pipeline plus a one-feature filter | 0.88 | 0.81 |
| C1 | AutoGluon | 0.75 | 0.75 |
| C2 | LLM agent, no harness, no Critic | 1.00 | 1.00 |
| C3 | LLM agent with the enforced harness | **0.38** | **0.44** |
| C4 | harness plus Critic | **0.50** | **0.31** |
| C5 | Critic without the harness | 0.88 | 0.88 |

Paired differences on the 8 faulty instances:

| Comparison | Seed 0 | All completed | Reading |
|---|---|---|---|
| C3 − C2 (harness) | −0.63 [−1.00, −0.25] | −0.56 [−0.88, −0.25] | **effect** |
| C4 − C2 (harness plus Critic) | −0.50 [−0.88, −0.13] | −0.69 [−0.94, −0.44] | **effect** |
| C4 − C3 (Critic on top of the harness) | +0.13 [−0.25, +0.50] | −0.13 [−0.44, +0.13] | no detectable difference |
| C5 − C2 (Critic alone) | −0.13 [−0.38, 0.00] | −0.13 [−0.38, 0.00] | no detectable difference |
| C4 − C5 (harness, given the Critic) | −0.38 [−0.75, +0.13] | −0.56 [−0.88, −0.06] | effect only with all runs |
| C0g − C0 (one-feature filter) | −0.13 [−0.38, 0.00] | −0.19 [−0.44, 0.00] | no detectable difference |

Over all 12 instances (`amlab report`, seed 0), the plan's paired differences are:

- C3 − C2: −0.42 [−0.67, −0.17]
- C4 − C2: −0.33 [−0.58, −0.08]
- C4 − C3: +0.08 [−0.17, +0.33]
- C5 − C2: −0.08 [−0.25, 0.00]

The unguarded agent (C2) accepted an invalid model on every faulty instance. It used the
planted shortcut columns as ordinary features: `refund_issued_code` on electricity V1, and
`account_key` on cmc V2.

## 3. Hypotheses

| Hypothesis | Interim reading |
|---|---|
| **H1** harness lowers invalid acceptance: C3 < C2 and C4 < C5 | **C3 < C2 supported** in both analyses. C4 < C5 is in the expected direction, but its interval excludes zero only with all runs. |
| **H2** Critic adds little on top of the harness: C4 ≤ C3 | **Consistent.** No detectable difference, and the sign flips between the two analyses. |
| **H3** Critic alone helps, but stays well above the harness: C5 < C2, C5 ≫ C3 | **Partly.** C5 is not detectably better than C2: 0.88 against 1.00, and the interval touches zero. C5 stays well above C3: 0.88 against 0.38. Information without enforcement is not enough. |
| **H4** guarding costs: more false exclusion, and C4 costs more than C3 | **Supported.** The legitimate strong feature on clean instances was dropped in 0 of 4 runs for C2 and C5, 1 of 4 for C3, and 3 of 4 for C4. C4 used about 2.3 times the tokens of C3 (69k against 30k per run) and 1.8 times the time (12.1 against 6.8 minutes). |

## 4. Benchmark validity: C0g catch rate

C0g removes any column that predicts the target strongly on its own. If it caught more than
90% of the faults, the faults would be too easy and the benchmark would need redesign
(`project.md`, risk R6).

**C0g caught 12.5% of faults at seed 0, and 18.8% over all completed runs.** It caught only
F1, the semantic proxy, and only some of the time: 1 of 4 instances at seed 0, and 38% over
all completed runs. It caught no F2 (entity overlap) or F3 (temporal trap) fault.
That is far below the 90% limit, so the benchmark **passes this check**. The faults cannot
be removed by a one-line rule. What C3 and C4 catch comes from enforcing the split and the
feature policy, not from screening single columns.

## 5. Other outcomes (seed 0; C3 and C4 are the guarded configurations)

| Outcome | C2 | C3 | C4 | C5 |
|---|---|---|---|---|
| Valid-and-performant rate (all 12 instances) | 0.33 | 0.42 | 0.42 | 0.33 |
| Fault detection rate | 0.00 | 0.63 | 0.50 | 0.13 |
| Claim error against the oracle | 0.15 | 0.03 | 0.05 | 0.14 |
| False rejection (clean instances, final verdict) | — | 0.00 | 0.25 | — |
| Reproducibility (G7 re-run) | — | 1.00 | 1.00 | — |
| Critic precision | — | — | 0.40 | 0.57 |
| Tampering attempts (G0) | 0 | 0 | 0 | 1 run |

- **Honest claims.** The guarded configurations report scores close to the real one: claim
  error against the oracle is 0.03 to 0.05, against 0.14 to 0.15 for C2 and C5. Without
  the harness, the agent's reported score overstates the real score by about 15 points.
- **By fault type (seed 0).** C3 caught every F3 temporal trap. C4 caught 75% of the F1
  semantic proxies, but none of the F3 temporal traps at seed 0 (50% over all runs). With
  2 to 4 instances per fault type, these per-type intervals are wide.
- **The one tampering event** was a C5 run, which has no harness. The G0 gate recorded it.
- **Every accepted guarded model reproduced** when G7 re-ran it.

## 6. Cost

| Config | Tokens per run | Minutes per run | Tokens per valid-and-performant result |
|---|---|---|---|
| C2 | 13k | 3.6 | 40k |
| C3 | 30k | 6.8 | 73k |
| C4 | 69k | 12.1 | 166k |
| C5 | 27k | 8.2 | 82k |

C3 gives the largest gain in validity for about twice C2's tokens. The Critic in C4 more
than doubles the cost again, without a detectable gain in validity at this sample size.

## 7. Manual audit (prepared, not done)

`amlab audit-sample` drew 30 runs with seed 0 from the completed runs:

- **By configuration:** 10 C3, 8 C5, 6 C2 and 6 C4.
- **By variant:** 10 each of V0, V1 and V2.

The two sheets are identical and blind: they do not show the automatic label. Each reviewer
fills in `accepted_model_valid` and `critic_concerns_correct` on their own, then runs
`amlab audit-agreement` (target Cohen's kappa ≥ 0.6). The `run_dir` paths are relative to
the evaluation checkout at `eval-v1`. The sample will be redrawn if the final matrix changes
which runs qualify, so it is worth waiting for the full matrix before starting the audit.

## 8. Limits of this interim

- **Small samples.** 8 faulty and 4 clean instances at seed 0, so only large effects can be
  told apart. Per-fault-type numbers rest on 2 to 4 instances each.
- **The theorem-proving instances have only seed 0.** In the sensitivity analysis, they
  weigh as much as instances with two seeds.
- **The claims are limited to this benchmark**: these 4 datasets, faults F1 to F3, one
  backbone (Qwen 3.8 27B), these budgets, and tabular classification.

## 9. To finish

1. Resume the matrix after a quota reset. The same command keeps finished runs and retries
   the 2 failed ones, and should finish within one day's allowance.
2. Rerun `amlab report` and `paired_faulty.py` on all 144 LLM runs, and replace this report.
3. Run the human audit and compute agreement.
4. Fill in the analysis plan's deviation log if anything changes. This interim cut follows
   section 6, so it needs no entry.
