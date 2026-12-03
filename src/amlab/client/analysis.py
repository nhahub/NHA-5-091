"""The client's results page: everything a finished run can show, in plain language.

Built after the run ends, never during it, so nothing here can reach the agent. The model
is untrusted code (the agent wrote it), so every prediction goes through the sandbox
`predict` task, exactly as the lockbox check does. Held-out rows are the run's own lockbox,
rebuilt from the recorded seed and budgets.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amlab.assist.knowledge import estimators_in
from amlab.evaluation.harness import LabelEncoder
from amlab.evaluation.metrics import oriented, score
from amlab.ledger import read_ledger
from amlab.sandbox import SandboxExecutor, SandboxJob, make_backend
from amlab.settings import read_yaml, sandbox_backend_name
from amlab.splits import SplitManager

CHECK_NAMES = {
    "G0": ("No tampering", "The agent's code never touched the evaluator, the splits or the "
                           "hidden data."),
    "G1": ("Clean training folds", "Every preprocessing step was fit inside the training part "
                                   "of each fold, so nothing leaked from the test part."),
    "G2": ("No copied rows", "No row appears on both the training and the testing side."),
    "G3": ("Not luck", "With shuffled labels the model falls to chance, so it learned real "
                       "patterns."),
    "G4": ("No answer leaks", "No blocked column and no column that gives the answer away."),
    "G5": ("No future data", "When rows have dates, the model only learns from the past."),
    "G6": ("Holds up on hidden data", "The score on rows the agent never saw matches the "
                                      "promised score."),
    "G7": ("Reproducible", "Training again with the same settings gives the same result."),
    "G8": ("Within your limits", "Size, speed and model type meet the limits you set."),
}
VERDICT_TEXT = {
    "valid_performant": ("Ready to use", "success"),
    "valid_underperforming": ("Trustworthy, but below your goal", "warning"),
    "suspect_unresolved": ("Not confirmed", "warning"),
    "invalid": ("Rejected", "danger"),
    "no_candidate": ("No trustworthy model found", "danger"),
    "not_assessed": ("Not checked", "warning"),
}
FAMILY = {
    "HistGradientBoostingClassifier": "Gradient boosting", "GradientBoostingClassifier":
    "Gradient boosting", "LGBMClassifier": "LightGBM", "XGBClassifier": "XGBoost",
    "RandomForestClassifier": "Random forest", "ExtraTreesClassifier": "Extra trees",
    "LogisticRegression": "Logistic regression", "DecisionTreeClassifier": "Decision tree",
    "SVC": "Support vector machine", "KNeighborsClassifier": "Nearest neighbours",
    "MLPClassifier": "Neural network", "GaussianNB": "Naive Bayes",
    "LinearDiscriminantAnalysis": "Linear discriminant", "RidgeClassifier": "Ridge classifier",
    "SGDClassifier": "Linear (SGD)", "AdaBoostClassifier": "AdaBoost",
    "BaggingClassifier": "Bagging", "StackingClassifier": "Stacked ensemble",
    "VotingClassifier": "Voting ensemble", "CatBoostClassifier": "CatBoost",
}
MAX_IMPORTANCE_FEATURES = 40


def model_family(source: str | None) -> str:
    found = [FAMILY.get(e, e) for e in estimators_in(source) if e.endswith(("Classifier", "NB",
                                                                            "Regression", "SVC",
                                                                            "Analysis"))]
    if not found:
        return "Custom model"
    return " + ".join(dict.fromkeys(found))


def _entries(run_dir: Path) -> list[dict[str, Any]]:
    return read_ledger(run_dir / "ledger.jsonl")


def _first(entries: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    return next((e["payload"] for e in entries if e["kind"] == kind), None)


def _last(entries: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    return next((e["payload"] for e in reversed(entries) if e["kind"] == kind), None)


def experiments_table(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outcomes: dict[str, list[str]] = {}
    critic: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        p = e["payload"] or {}
        if e["kind"] == "submission" and p.get("experiment_id"):
            outcomes.setdefault(p["experiment_id"], []).append(p.get("outcome") or "")
        if e["kind"] == "critic_review":
            critic.setdefault(p["experiment_id"], []).append(p.get("review") or {})
    rows = []
    for e in entries:
        if e["kind"] != "experiment":
            continue
        p = e["payload"]
        cv = p.get("cv") or {}
        source = (p.get("spec") or {}).get("pipeline_source")
        problems = [f"{CHECK_NAMES.get(g['gate'], (g['gate'],))[0]}: {g['summary']}"
                    for g in p.get("gates") or [] if g["status"] in ("fail", "suspect")]
        fold_scores = [f.get("score") for f in cv.get("folds") or []]
        score_value = cv.get("mean") if cv else None
        if score_value is None:
            score_value = p.get("claimed_score")
        status = p.get("status")
        submitted = outcomes.get(p["experiment_id"], [])
        rows.append({
            "id": p["experiment_id"], "model": model_family(source), "status": status,
            "score": score_value, "std": cv.get("std") if cv else None,
            "fold_scores": [s for s in fold_scores if s is not None],
            "n_features": len(p.get("features") or []), "features": p.get("features") or [],
            "rationale": (p.get("rationale") or "")[:600], "problems": problems,
            "error": p.get("error"), "submissions": submitted,
            "accepted": any(o.startswith("accepted") for o in submitted),
            "critic": [{"decision": r.get("decision"), "concerns": r.get("concerns") or [],
                        "summary": r.get("summary")} for r in critic.get(p["experiment_id"], [])],
            "fit_time_s": round(sum(f.get("fit_time_s") or 0 for f in cv.get("folds") or []), 2),
        })
    return rows


def timeline(entries: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Plain-language story of a run, for the live view and the results page."""
    out: list[dict[str, Any]] = []
    for e in entries:
        p = e["payload"] or {}
        kind, ts = e["kind"], e.get("ts")
        item: dict[str, Any] | None = None
        if kind == "split_plan":
            item = {"icon": "split", "tone": "info",
                    "text": f"Set aside {p.get('n_lockbox')} rows as hidden test data the agent "
                            f"never sees, and split the other {p.get('n_selection')} into "
                            f"{p.get('n_folds')} folds."}
        elif kind == "feature_policy":
            blocked = (p.get("excluded_unavailable") or []) + (p.get("excluded_suspect") or []) \
                + (p.get("excluded_entity") or [])
            item = {"icon": "shield", "tone": "info",
                    "text": (f"Blocked {len(blocked)} risky column(s): {', '.join(blocked)}."
                             if blocked else "Checked every column: none needed blocking.")}
        elif kind == "decision" and p.get("action") == "run":
            item = {"icon": "bulb", "tone": "neutral", "text": "Planning the next experiment.",
                    "detail": (p.get("rationale") or "")[:400]}
        elif kind == "experiment":
            cv = p.get("cv") or {}
            value = cv.get("mean") if cv.get("mean") is not None else p.get("claimed_score")
            model = model_family((p.get("spec") or {}).get("pipeline_source"))
            if p.get("status") == "ok":
                text = f"Tried {model}: {metric.replace('_', ' ')} {value:.3f}." if value \
                    is not None else f"Tried {model}."
                item = {"icon": "flask", "tone": "success", "text": text, "score": value,
                        "experiment": p["experiment_id"]}
            elif p.get("status") == "rejected":
                failed = [CHECK_NAMES.get(g["gate"], (g["gate"],))[0] for g in p.get("gates")
                          or [] if g["status"] == "fail"]
                item = {"icon": "alert", "tone": "danger", "score": value,
                        "experiment": p["experiment_id"],
                        "text": f"Rejected {model}: failed {', '.join(failed) or 'a check'}."}
            else:
                item = {"icon": "alert", "tone": "warning", "experiment": p["experiment_id"],
                        "text": f"{model} didn't finish: {(p.get('error') or '')[:160]}"}
        elif kind == "critic_review":
            review = p.get("review") or {}
            if review.get("decision") == "veto":
                item = {"icon": "eye", "tone": "warning",
                        "text": "The reviewer raised concerns: "
                                + "; ".join(review.get("concerns") or [])[:300]}
            else:
                item = {"icon": "eye", "tone": "success", "text": "The reviewer approved it."}
        elif kind == "human_approval":
            note = str(p.get("note") or "").strip()
            if p.get("approved"):
                text = "You approved it."
            elif p.get("reviewer") == "timeout":
                text = "No answer came in time, so it counts as refused."
            else:
                text = "You refused it. The agent will change its approach."
            item = {"icon": "user", "tone": "success" if p.get("approved") else "warning",
                    "text": text}
            if note and p.get("reviewer") != "timeout":
                item["detail"] = f"Your note: {note}"
        elif kind == "budget_extended":
            item = {"icon": "redo", "tone": "info",
                    "text": "One more experiment was allowed so the agent can act on your note."}
        elif kind == "submission" and p.get("outcome") == "accepted":
            item = {"icon": "check", "tone": "success",
                    "text": f"Accepted {p.get('experiment_id')}. Training the final model."}
        elif kind == "lockbox" and p:
            item = {"icon": "lock", "tone": "info",
                    "text": f"Scored once on the hidden rows: {p.get('score'):.3f}."
                    if p.get("score") is not None else "The hidden-data check didn't run."}
        elif kind == "run_finished":
            item = {"icon": "flag", "tone": "neutral", "text": "Finished."}
        if item:
            out.append({"ts": ts, **item})
    return out


def checklist(gates: list[dict[str, Any]], live: bool = False) -> list[dict[str, Any]]:
    by_gate = {g["gate"]: g for g in gates}
    out = []
    for gate, (name, about) in CHECK_NAMES.items():
        g = by_gate.get(gate)
        status = g["status"] if g else ("pending" if live else "not_applicable")
        out.append({"gate": gate, "name": name, "about": about, "status": status,
                    "detail": g["summary"] if g else ""})
    return out


def live_status(run_dir: Path) -> dict[str, Any]:
    """What the live view polls while a run is going."""
    entries = _entries(run_dir)
    started = _first(entries, "run_started") or {}
    contract = started.get("contract") or {}
    metric = contract.get("metric", "score")
    gates: list[dict[str, Any]] = []
    for e in entries:
        if e["kind"] in ("gate_table", "experiment") and e["payload"].get("gates"):
            gates = e["payload"]["gates"]
    budgets = started.get("budgets") or {}
    exps = experiments_table(entries)
    best = max((r["score"] for r in exps if r["status"] == "ok" and r["score"] is not None),
               default=None)
    tokens = sum((e["payload"].get("input_tokens") or 0) + (e["payload"].get("output_tokens")
                                                            or 0)
                 for e in entries if e["kind"] == "llm_call")
    return {
        "done": (run_dir / "scorecard.json").exists(),
        "report_ready": (run_dir / "client" / "report.json").exists(),
        "metric": metric, "goal": contract.get("success_threshold"),
        "target": contract.get("target"),
        "experiments": exps, "best": best,
        "max_experiments": budgets.get("max_experiments"),
        "timeline": timeline(entries, metric), "checks": checklist(gates, live=True),
        "tokens": tokens, "started": entries[0]["ts"] if entries else None,
        "last": entries[-1]["ts"] if entries else None,
    }


# ------------------------------------------------------------------ held-out analysis


def _lockbox(contract_path: Path, started: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                    Any]:
    from amlab.orchestration import load_contract, load_dataset

    contract = load_contract(contract_path)
    data = load_dataset(contract)
    budgets = started.get("budgets") or {}
    splitter = SplitManager(contract, n_folds=int(budgets.get("n_folds", 5)),
                            lockbox_fraction=float(budgets.get("lockbox_fraction", 0.2)),
                            seed=int(started.get("seed", 0)))
    plan = splitter.plan(data)
    selection = SplitManager.selection_frame(data, plan)
    lockbox = data.iloc[plan.lockbox_positions].reset_index(drop=True)
    return selection, lockbox, contract


def _binary_curves(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import precision_recall_curve, roc_curve

    fpr, tpr, _ = roc_curve(y, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 80)).astype(int))
    prec, rec, _ = precision_recall_curve(y, p)
    keep_pr = np.unique(np.linspace(0, len(prec) - 1, min(len(prec), 80)).astype(int))
    thresholds = []
    for t in np.round(np.arange(0.0, 1.0001, 0.02), 2):
        flag = p >= t
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum())
        tn = int((~flag & (y == 0)).sum())
        thresholds.append({"t": float(t), "flagged": round(float(flag.mean()), 4),
                           "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                           "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                           "accuracy": round((tp + tn) / len(y), 4), "tp": tp, "fp": fp,
                           "fn": fn, "tn": tn})
    order = np.argsort(-p)
    positives = max(int((y == 1).sum()), 1)
    capture = []
    for share in range(5, 101, 5):
        k = max(1, int(round(len(y) * share / 100)))
        capture.append({"share": share / 100,
                        "captured": round(float((y[order[:k]] == 1).sum() / positives), 4)})
    hist_edges = np.linspace(0, 1, 21)
    return {
        "roc": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr[keep], tpr[keep],
                                                                       strict=True)],
        "pr": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(rec[keep_pr],
                                                                       prec[keep_pr],
                                                                       strict=True)],
        "thresholds": thresholds, "capture": capture,
        "base_rate": round(float((y == 1).mean()), 4),
        "score_hist": {"edges": hist_edges.round(2).tolist(),
                       "negative": np.histogram(p[y == 0], hist_edges)[0].tolist(),
                       "positive": np.histogram(p[y == 1], hist_edges)[0].tolist()},
    }


def _per_class(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> list[dict[str, Any]]:
    out = []
    for i, label in enumerate(classes):
        tp = int(((pred == i) & (y == i)).sum())
        fp = int(((pred == i) & (y != i)).sum())
        fn = int(((pred != i) & (y == i)).sum())
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p and r else None
        out.append({"label": label, "support": int((y == i).sum()),
                    "precision": None if p is None else round(p, 4),
                    "recall": None if r is None else round(r, 4),
                    "f1": None if f1 is None else round(f1, 4)})
    return out


def _nice_step(span: float) -> float:
    """A slider step of 1, 2 or 5 times a power of ten, about a hundredth of the range."""
    raw = max(span / 100, 1e-6)
    power = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5, 10):
        if raw <= factor * power:
            return float(f"{factor * power:.6g}")
    return float(f"{10 * power:.6g}")


def feature_ranges(selection: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    """Inputs for the what-if form: a typical row and the range of each feature."""
    out = []
    for col in features:
        s = selection[col]
        if pd.api.types.is_bool_dtype(s):
            out.append({"name": col, "kind": "boolean", "default": bool(s.mode().iloc[0])})
        elif pd.api.types.is_numeric_dtype(s):
            q = s.quantile([0.01, 0.5, 0.99])
            integer = bool(np.all(np.mod(s.dropna().to_numpy(dtype=float), 1) == 0))
            lo, mid, hi = (float(q.iloc[0]), float(q.iloc[1]), float(q.iloc[2]))
            out.append({"name": col, "kind": "integer" if integer else "number",
                        "min": lo, "max": hi, "default": round(mid, 6),
                        "step": 1 if integer else _nice_step(hi - lo),
                        "missing": bool(s.isna().any())})
        else:
            values = s.astype("string").dropna().value_counts().head(30).index.tolist()
            out.append({"name": col, "kind": "category", "options": [str(v) for v in values],
                        "default": str(values[0]) if values else ""})
    return out


def coerce_rows(rows: pd.DataFrame, selection: pd.DataFrame, features: list[str]
                ) -> pd.DataFrame:
    """Give client-supplied rows the dtypes the model was trained on."""
    missing = [f for f in features if f not in rows.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    out = pd.DataFrame(index=rows.index)
    for col in features:
        ref = selection[col]
        value = rows[col]
        if pd.api.types.is_bool_dtype(ref):
            out[col] = value.map(lambda v: str(v).strip().lower() in ("1", "true", "yes"))
        elif pd.api.types.is_numeric_dtype(ref):
            numbers = pd.to_numeric(value, errors="coerce")
            if ref.dtype.kind in "iu" and numbers.notna().all() and \
                    bool(np.all(np.mod(numbers.to_numpy(dtype=float), 1) == 0)):
                out[col] = numbers.astype(ref.dtype)
            else:
                out[col] = numbers.astype("float64")
        else:
            out[col] = value.map(lambda v: None if pd.isna(v) or v == "" else str(v)
                                 ).astype(object)
    return out.reset_index(drop=True)


def make_executor(run_dir: Path) -> SandboxExecutor:
    return SandboxExecutor(make_backend(sandbox_backend_name()), run_dir / "client" / "sandbox")


def _model_path(run_dir: Path, scorecard: dict[str, Any]) -> Path | None:
    kept = run_dir / "client" / "model.pkl"
    if kept.exists():
        return kept
    raw = scorecard.get("final_model_path")
    if not raw or not Path(raw).exists():
        return None
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw, kept)
    return kept


def predict_proba(run_dir: Path, X: pd.DataFrame, *, executor: SandboxExecutor | None = None,
                  extra: dict[str, pd.DataFrame] | None = None) -> dict[str, np.ndarray]:
    """Probabilities from the run's final model, computed inside the sandbox."""
    scorecard = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    model = _model_path(run_dir, scorecard)
    if model is None:
        raise FileNotFoundError("this run has no trained model")
    classes = json.loads((run_dir / "client" / "classes.json").read_text(encoding="utf-8")) \
        if (run_dir / "client" / "classes.json").exists() else None
    n_classes = len(classes) if classes else int(scorecard.get("n_classes") or 2)
    sets = {"x": X, **(extra or {})}
    res = (executor or make_executor(run_dir)).run(SandboxJob(
        task="predict", source=scorecard["final_source"], n_classes=n_classes,
        label="client-predict", model_path=model, predict_sets=sets, time_limit_s=300))
    if not res.ok:
        raise RuntimeError(f"prediction failed: {res.status}: {res.error}")
    return res.predictions


def build_report(run_dir: Path, executor: SandboxExecutor | None = None) -> dict[str, Any]:
    """Write `client/report.json` for a finished run and return it."""
    run_dir = Path(run_dir)
    entries = _entries(run_dir)
    started = _first(entries, "run_started") or {}
    scorecard = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    contract_info = started.get("contract") or {}
    metric = contract_info.get("metric") or scorecard.get("metric")
    verdict = scorecard.get("verdict") or {}
    title, tone = VERDICT_TEXT.get(verdict.get("label", ""), ("Finished", "neutral"))
    exps = experiments_table(entries)
    policy = _first(entries, "feature_policy") or {}
    audit = _first(entries, "audit_report") or {}
    report: dict[str, Any] = {
        "run": run_dir.name, "metric": metric, "goal": scorecard.get("success_threshold"),
        "higher_is_better": metric != "log_loss",
        "target": contract_info.get("target"), "task": contract_info.get("task"),
        "verdict": {"label": verdict.get("label"), "title": title, "tone": tone,
                    "reasons": verdict.get("reasons") or []},
        "promised": scorecard.get("claimed_score"), "real": scorecard.get("lockbox_score"),
        "cv": scorecard.get("harness_cv_score"),
        "accepted": scorecard.get("accepted_experiment"),
        "model": model_family(scorecard.get("final_source")),
        "features": scorecard.get("final_features") or [],
        "blocked": {"you blocked": policy.get("excluded_unavailable") or [],
                    "gives the answer away": policy.get("excluded_suspect") or [],
                    "entity column": policy.get("excluded_entity") or []},
        "experiments": exps,
        "checks": checklist(scorecard.get("gates") or []),
        "timeline": timeline(entries, metric or "score"),
        "cost": {"tokens": (scorecard.get("experimenter_tokens") or 0)
                 + (scorecard.get("critic_tokens") or 0),
                 "minutes": round((scorecard.get("duration_s") or 0) / 60, 1),
                 "llm_calls": scorecard.get("llm_calls")},
        "end_reason": scorecard.get("end_reason"),
        "data": {"rows": audit.get("n_rows"), "classes": audit.get("class_counts")},
        "config": (started.get("config") or {}).get("config_id"),
        "has_model": False,
    }
    contract_path = run_dir / "contract.yaml"
    model = _model_path(run_dir, scorecard)
    if model is not None and contract_path.exists() and report["features"]:
        selection, lockbox, contract = _lockbox(contract_path, started)
        encoder = LabelEncoder(pd.concat([selection[contract.target], lockbox[contract.target]]))
        classes = [str(c) for c in encoder.classes]
        (run_dir / "client").mkdir(parents=True, exist_ok=True)
        (run_dir / "client" / "classes.json").write_text(json.dumps(classes), encoding="utf-8")
        features = report["features"]
        X = lockbox[features]
        y = encoder.encode(lockbox[contract.target])
        rng = np.random.default_rng(0)
        ranked = features[:MAX_IMPORTANCE_FEATURES]
        permuted = {}
        for i, col in enumerate(ranked):
            shuffled = X.copy()
            shuffled[col] = shuffled[col].to_numpy()[rng.permutation(len(X))]
            permuted[f"perm_{i}"] = shuffled
        preds = predict_proba(run_dir, X, executor=executor, extra=permuted)
        proba = preds["x"]
        base = score(metric, y, proba, top_k=contract.top_k)
        importance = []
        for i, col in enumerate(ranked):
            drop = oriented(metric, base) - oriented(metric, score(metric, y, preds[f"perm_{i}"],
                                                                   top_k=contract.top_k))
            importance.append({"feature": col, "drop": round(float(drop), 5)})
        importance.sort(key=lambda r: -r["drop"])
        pred = proba.argmax(axis=1)
        confusion = np.zeros((len(classes), len(classes)), dtype=int)
        for t, p in zip(y, pred, strict=True):
            confusion[t, p] += 1
        report.update({
            "has_model": True, "classes": classes, "n_holdout": int(len(y)),
            "holdout_score": round(float(base), 5),
            "accuracy": round(float((pred == y).mean()), 4),
            "confusion": confusion.tolist(), "per_class": _per_class(y, pred, classes),
            "importance": importance,
            "inputs": feature_ranges(selection, features),
        })
        if len(classes) == 2 and len(np.unique(y)) == 2:
            report["binary"] = _binary_curves(y, proba[:, 1])
    out = run_dir / "client" / "report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def load_selection(run_dir: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Training rows, final features and class names, for scoring new rows."""
    entries = _entries(run_dir)
    started = _first(entries, "run_started") or {}
    scorecard = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    selection, _, _ = _lockbox(run_dir / "contract.yaml", started)
    classes = json.loads((run_dir / "client" / "classes.json").read_text(encoding="utf-8"))
    return selection, scorecard.get("final_features") or [], classes


def score_rows(run_dir: Path, rows: pd.DataFrame, executor: SandboxExecutor | None = None
               ) -> pd.DataFrame:
    """Add a prediction column and one probability column per class to `rows`."""
    selection, features, classes = load_selection(run_dir)
    X = coerce_rows(rows, selection, features)
    proba = predict_proba(run_dir, X, executor=executor)["x"]
    out = rows.reset_index(drop=True).copy()
    out["prediction"] = [classes[i] for i in proba.argmax(axis=1)]
    for i, label in enumerate(classes):
        out[f"probability_{label}"] = proba[:, i].round(5)
    return out


def contract_yaml(run_dir: Path) -> dict[str, Any]:
    return read_yaml(run_dir / "contract.yaml")


__all__ = ["CHECK_NAMES", "build_report", "checklist", "coerce_rows", "experiments_table",
           "feature_ranges", "live_status", "model_family", "predict_proba", "score_rows",
           "timeline"]
