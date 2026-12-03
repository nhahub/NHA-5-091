# 6. Testing and quality assurance

## 6.1 Test plan

| Level | Goal | Tool | Where | When |
|---|---|---|---|---|
| Unit | Each component behaves to its spec in isolation | pytest | `tests/unit/` (94 tests) | Every push (CI) |
| Integration | Components work together: full runs with scripted LLM replies, CLI, matrix, web API | pytest, FastAPI TestClient | `tests/integration/` (46) | Every push (CI) |
| Security | Agent code cannot escape the sandbox or read the lockbox | pytest, scripted attacks | `tests/security/` (46) | Every push; Docker part in its own CI job |
| Benchmark | Every injected fault inflates CV and drops the oracle score | pytest, `amlab sanity` | `tests/benchmark/` (7) | Every push (CI) |
| Live system | The real LLM backbone runs end to end | `amlab llm-check`, trial and pilot matrices | `configs/matrix/` | Before the main evaluation |
| Acceptance | A client can go from CSV to downloaded model | Browser walkthrough | Web app | Before each release |
| Ground truth | Automatic labels match human judgement | Two-reviewer blind audit, Cohen's kappa | `docs/results/interim/audit-*.csv` | Sheets ready (seed 0 runs, all valid); not yet labelled |

**Entry and exit criteria.** A change merges only when lint (`ruff`), type check (`mypy`)
and the test suite pass, and coverage on harness and gates is at least 80%. The evaluation
version is frozen (`eval-v1`) only after the pilot passes and every benchmark instance
passes its sanity test.

**Test isolation.** An autouse fixture strips every `AMLAB_*`, `LANGSMITH_*` and
`*_API_KEY` variable and disables `.env` loading, so no test can call a real provider.
LLM calls in tests use the `scripted` provider, which replays fixed replies.

## 6.2 Key test cases

| ID | Scenario | Input | Expected result | Test |
|---|---|---|---|---|
| TC-01 | Contract validation | `top_k_accuracy` on a binary task | Rejected before the run | unit: contracts |
| TC-02 | Duplicates never split across folds | Data with exact twin rows | Twins land in the same fold | unit: splits |
| TC-03 | Lockbox is read once | Two `lockbox_check` calls | Second raises `LockboxAlreadyRead` | unit: splits |
| TC-04 | Ledger tamper detection | Edit one byte of an entry | `verify-ledger` names the broken entry | unit: ledger |
| TC-05 | Token cap | Experimenter exceeds its cap | `TokenBudgetExceeded`, run ends with that reason | unit: llm |
| TC-06 | Static scan | Pipeline imports `subprocess` | G0 Fail | unit: code scan |
| TC-07 | Shortcut screen | Column equal to the target | G4 Suspect, column excluded under the binding audit | unit: gates |
| TC-08 | Permuted labels | Pipeline fitted on leaked labels | G3 Fail above the chance band | unit: gates |
| TC-09 | Critic authority | Critic vetoes in C4; Critic vetoes in C5 | C4: candidate is Suspect and the loop continues. C5: veto recorded but does not block | integration: runs e2e |
| TC-10 | Full guarded run | Scripted C4 run on a faulty instance | Leak flagged, valid model or no acceptance, complete ledger | integration: runs e2e |
| TC-11 | Matrix resume | Infrastructure error mid-matrix | Finished runs kept, failed run retried | integration: matrix |
| TC-12 | Quota failure | Provider returns quota exceeded mid-matrix | Matrix halts; the run is an `infra_error`, not an agent failure | integration: matrix |
| TC-13 | Approval refusal | Person refuses, agent resubmits the same experiment | Resubmission refused; timeout ends the run | integration: assist |
| TC-14 | Client contract form | Bad contract or a path outside the data folder | Rejected with the reason; read-only mode turns writes off | integration: dashboard |
| TC-15 | Client package | Download the zip and run `predict.py` | Same predictions as the sandboxed scorer | integration: client |
| TC-16 | Sandbox attacks | Read lockbox, write outside, network, DNS, subprocess, `os.system`, read env secret, builtins escape, subclass walk, `__import__` trick, pandas read | Every attack blocked, on both backends | security |
| TC-17 | Resource caps | Memory hog; infinite loop | Killed at the memory cap; killed at the time limit | security (Docker) |
| TC-18 | No labels in sandbox | Inspect the job folder | Validation labels never present | security |
| TC-19 | Fault sanity | Build every development instance | Every fault inflates CV and drops the oracle score | benchmark |

## 6.3 Automated testing results

| Run | Result |
|---|---|
| Last full suite (client app commit, 30 Nov) | **183 passed**, 0 failed, Docker tests included; 91% coverage; `ruff` and `mypy` clean |
| Suite today | 193 tests collected (94 unit, 46 integration, 46 security, 7 benchmark; 24 need Docker) after a teammate's dashboard fix added tests |
| Attack suite | Every scenario blocked on the local and the Docker backend |
| Benchmark sanity | All 12 evaluation instances and all development instances pass |

Run them:

```bash
pytest -q                 # everything that does not need Docker
pytest -m docker -q       # sandbox image tests (build the image first)
ruff check src tests apps && mypy
```

## 6.4 Bug reports

Bugs found by testing and live runs, and how each was resolved. Full detail is in
[PROGRESS.md](../../PROGRESS.md).

| ID | Found by | Bug | Impact | Resolution |
|---|---|---|---|---|
| B-01 | Live runs | Sandbox image lacked `libgomp1`, so LightGBM could not load | Every LightGBM pipeline failed | Added the library; Docker test fits LightGBM and XGBoost |
| B-02 | Live runs | Drop-feature verification broke on pipelines that name their columns; the Critic read the failure as evidence | Wrong vetoes | The check holds the column constant instead; a failed check says it is not evidence |
| B-03 | Live runs | False exclusion missed features the agent itself left out | KPI too low (0.00 instead of 1.00 on the trial) | Counts features dropped from the feature list or unused in the code |
| B-04 | Live runs | The Experimenter stopped instead of submitting a below-goal model | Lost "valid but underperforming" outcomes | Prompt asks for the best defensible candidate |
| B-05 | Tests | A test loaded a developer's `.env` and called the real provider | Leaked network calls from tests | Autouse fixture strips keys and disables `.env` |
| B-06 | Pilot | Quota and outage errors were scored as agent failures | Biased results | Raised as `LLMUnavailable`, recorded as infrastructure errors, retried |
| B-07 | Pilot | 3 workers exceeded the provider's 2-request limit | Throttled runs | Every matrix uses 2 workers |
| B-08 | Matrix | `infra_error` rows counted as finished, so they were never retried | Missing runs | Latest row per run wins; failed runs are retried |
| B-09 | Dataset build | OpenML categories were integers in CSV but strings in the oracle Parquet | Oracle scores 0 or NaN | Both sets pass through one CSV round trip |
| B-10 | Client demo | After a refusal the agent resubmitted the same experiment; each timeout used quota | Hour-long loop | Refused experiments cannot be resubmitted; a timeout ends the run |
| B-11 | Client demo | ID-like columns were described as screened but were only flagged | Misleading text; ID used as a feature | The draft now proposes blocking ID-like columns |
| B-12 | Missing key | `amlab llm-check` crashed with an SDK `TypeError` when no key was set | Confusing error | Clear message naming the missing variable |
