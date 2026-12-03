# 7. User manual

Two kinds of users: a **client** who wants a model for their data (web app), and a
**researcher** who runs and analyses experiments (command line). Installation is in the
[main README](../../README.md).

## 7.1 Before you start

1. Install Python 3.12 and Docker Desktop, then install amlab as the README describes.
2. Build the sandbox image once:
   `docker build -f docker/sandbox.Dockerfile -t amlab-sandbox:0.2.0 .`
3. Copy `.env.example` to `.env` and set the LLM provider, the model and the name of the
   environment variable that holds your API key. Put the key in that variable. Never write
   the key in a config file.
4. Check the connection: `amlab llm-check`.

## 7.2 Client: from a CSV to a model

Start the web app and open `http://127.0.0.1:8000/`:

```bash
uvicorn apps.dashboard.app:app --host 127.0.0.1 --port 8000
```

| Step | What you do | What you see |
|---|---|---|
| 1. Data | Drop a CSV (up to 50 MB, at least 2 columns and 20 rows) | A health check: rows, columns, empty cells, duplicates, ID-like and date columns, a mini chart per column, warnings in plain words |
| 2. Goal | Write what you want to predict, for example "which customers will cancel next month" | A drafted contract: the target, the metric and its goal, and the columns proposed for blocking, each with its reason |
| 3. Confirm | Correct any field. Choose a preset: **Best and safest** (all checks plus a second AI reviewer), **Fast and cheap** (all checks, no reviewer, 4 experiments), **Must be explainable** (only models a person can read), or **Set my own limit** | A time and token estimate for your choice |
| 4. Live build | Wait, or approve the candidate if you switched approval on | Experiment scores as they arrive (rejected ones in red), the nine checks filling in, and a timeline in plain words |
| 5. Results | Explore | The verdict, the promised score next to the real score on hidden rows, every model tried, a threshold slider or confusion heatmap, feature importance, a what-if form and batch scoring |
| 6. Take it away | Click **Download** | A zip with the model, its code, `predict.py`, `requirements.txt`, a README and a printable report |

**Reading the verdict.**

| Verdict | Meaning | What to do |
|---|---|---|
| Valid and performant | Passed every applicable check and met your goal | Use it |
| Valid but underperforming | Passed every check, missed your goal | Lower the goal, add data, or allow more experiments |
| Suspect / unresolved | A check or the reviewer raised a concern that was not cleared | Read the concern before using the model |
| Invalid | A check failed by proof, for example a leaked column | Do not use it; fix the data or the contract |
| No model accepted | The budget ran out before a valid candidate | Rerun with a larger limit |

**Using the downloaded model.** Unzip it, run `pip install -r requirements.txt`, then
`python predict.py new_rows.csv predictions.csv`. Only load model files you trust: a model file is code.

**Common messages.**

| Message | Cause | Fix |
|---|---|---|
| Missing columns: … | The new CSV lacks columns the model needs | Add the named columns |
| The provider ran out of credit | The LLM daily quota is spent | Wait for the reset, then rerun |
| The reviewer did not answer in time | Approval timed out | Rerun and approve within the time limit |

## 7.3 Researcher: running and analysing experiments

| Task | Command |
|---|---|
| One run of a configuration | `amlab run --contract configs/contracts/<file>.yaml --config C4 --seed 0` |
| A reference baseline | `amlab baseline --contract <file>.yaml --config C0g --seed 0` |
| Build benchmark instances | `amlab build-instances data/manifests/eval/eval-*.yaml --out benchmark-instances/eval` |
| Check every fault | `amlab sanity --root benchmark-instances/eval` |
| The evaluation matrix | `amlab matrix --matrix configs/matrix/main.yaml` (resumes where it stopped) |
| KPIs and report | `amlab report --results runs/matrix/main/results.jsonl --out report.md` |
| Audit sample and sheets | `amlab audit-sample --results <results.jsonl> --out audit --n 30 --seed 0` |
| Reviewer agreement | `amlab audit-agreement sheet_a.csv sheet_b.csv` |
| Check a ledger | `amlab verify-ledger runs/<run>/ledger.jsonl` |
| Rebuild a results page | `amlab client-report --run-dir runs/<run>` |

Every run folder holds `ledger.jsonl` (the full evidence), `scorecard.md` (the gate table
and verdict) and `cost_report.md` (tokens and time). The research view at
`http://127.0.0.1:8000/lab` shows every ledger with its gates, verdict and a replay.

**Configurations:** C2 agent only, C3 agent with the enforced harness, C4 harness plus
Critic, C5 Critic without the harness; C0, C0g and C1 are references with no LLM.

## 7.4 Safety notes

- The web app listens on localhost only. Set `AMLAB_DASHBOARD_READ_ONLY=1` to turn off every
  action that writes or starts a run.
- Agent-written code always runs in the sandbox. The evaluation matrix refuses to run
  without Docker unless `allow_local_sandbox` is set.
- Use public or properly licensed data. Do not upload personal data.
