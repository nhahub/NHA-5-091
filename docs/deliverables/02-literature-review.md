# 2. Literature review

## 2.1 Related work and how amlab builds on it

| Area | Work | What it shows | How amlab uses it |
|---|---|---|---|
| Data leakage | Kaufman, Rosset, Perlich and Stitelman (2012), *Leakage in data mining: formulation, detection, and avoidance*, ACM TKDD | Leakage is common, hard to see in the score, and best prevented by design rather than detected afterwards | Faults F1 (target proxy) and F2 (entity overlap); prevention by construction |
| Leakage in ML research | Kapoor and Narayanan (2023), *Leakage and the reproducibility crisis in machine-learning-based science*, Patterns | A taxonomy of leakage types found across hundreds of published papers, most from preprocessing, duplicates and temporal mistakes | Gates G1 (fit inside folds), G2 (duplicates) and G5 (time order) |
| Selection bias | Cawley and Talbot (2010), *On over-fitting in model selection and subsequent selection bias in performance evaluation*, JMLR | Repeatedly choosing models on the same validation data inflates the reported score | The one-shot lockbox and gate G6 (lockbox gap) |
| Adaptive data analysis | Dwork et al. (2015), *The reusable holdout: preserving validity in adaptive data analysis*, Science | Feedback from a holdout leaks information about it | The lockbox is read once and gives no feedback to the agent |
| Permutation tests | Ojala and Garriga (2010), *Permutation tests for studying classifier performance*, JMLR | A model trained on shuffled labels should score at chance; anything above signals leakage | Gate G3 (permuted-label control) |
| AutoML | Feurer et al. (2015), *Efficient and robust automated machine learning* (auto-sklearn), NeurIPS; Erickson et al. (2020), *AutoGluon-Tabular*, arXiv | Strong automated pipelines that trust the split and features they are given | AutoGluon is reference C1. It also exploits injected leaks, which shows that automation alone is not validity |
| ML-engineering agents | Chan et al. (2024), *MLE-bench*, OpenAI, arXiv; Jiang et al. (2025), *AIDE*, arXiv; Guo et al. (2024), *DS-Agent*, ICML | LLM agents can now run Kaggle-style ML work end to end. MLE-bench notes agents sometimes break the rules | amlab asks the next question: when an agent reports a score, can it be trusted? |
| Specification gaming | Skalse et al. (2022), *Defining and characterizing reward hacking*, NeurIPS | An optimizer exploits flaws in how success is measured | The agent is treated as untrusted; metrics are computed outside its reach |

**Gap amlab addresses.** AutoML tools trust their inputs, and ML agents are scored mainly on
leaderboard performance. Little work measures, under controlled faults, how often an agent's
*accepted* model is invalid, and which safeguards change that. amlab contributes a
controlled comparison: the same agent with and without an enforced harness and an
independent Critic, on a benchmark where the right answer is known by construction. We
present it as a replication and extension of this work, not as a claim of novelty.

## 2.2 Feedback and evaluation

> **To be completed after the mentor review.** The mentor's assessment of the project goes
> here: strengths, concerns and requested changes.

| Date | Reviewer | Feedback | Action taken |
|---|---|---|---|
| [date] | [mentor] | [feedback] | [action] |

## 2.3 Suggested improvements

From our own review of the final results:

1. **More instances.** 8 faulty instances only separate large effects. More datasets, or
   more variants per dataset, would narrow the intervals.
2. **A second backbone.** Every result is tied to Qwen 3.8 27B. Repeating the matrix with
   another model (for example a Claude model, once API access exists) would test whether the
   findings transfer.
3. **Make the Critic cheaper or sharper.** The Critic nearly triples the cost of a guarded run
   without a detectable gain. Options: call it only when a gate returns Suspect, or give it
   targeted checks instead of a free review.
4. **Reduce false exclusions.** C4 dropped the legitimate strong feature in 4 of 7 clean
   runs. A check that tests whether the feature still predicts under a group or time split
   could tell a leak from a genuinely strong signal more often than dropping it does.
5. **Regression and time-series tasks**, which are out of scope today.
6. **Hosted deployment** of the client app with user accounts, instead of localhost only.

## 2.4 Final grading criteria

> **To be completed from the DEPI rubric.** The breakdown of marks below is a placeholder
> until the official criteria are confirmed.

| Area | Weight | Evidence in this repository |
|---|---|---|
| Documentation | [__%] | `docs/`, this folder |
| Implementation | [__%] | `src/amlab/`, `apps/dashboard/` |
| Testing | [__%] | `tests/`, [06-testing.md](06-testing.md) |
| Presentation | [__%] | Slides and infographic ([presentation.md](presentation.md)) |
