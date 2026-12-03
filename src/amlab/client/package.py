"""The download a client takes away: model, prediction script, requirements and report."""

from __future__ import annotations

import io
import json
import re
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Any

from amlab.client.report_html import render_report_html
from amlab.ledger import read_ledger

PREDICT_PY = '''"""Score new rows with the model from your amlab run.

    pip install -r requirements.txt
    python predict.py new_rows.csv predictions.csv

The input needs the columns listed in features.json (other columns are kept and ignored).
The output adds a prediction column and one probability column per class.
"""

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

import agent_pipeline  # noqa: F401  (the model's own code; needed to load model.pkl)

HERE = Path(__file__).resolve().parent


def main(src, dst):
    features = json.loads((HERE / "features.json").read_text())
    classes = json.loads((HERE / "classes.json").read_text())
    rows = pd.read_csv(src)
    missing = [f for f in features if f not in rows.columns]
    if missing:
        sys.exit("missing columns: " + ", ".join(missing))
    with open(HERE / "model.pkl", "rb") as fh:
        model = pickle.load(fh)  # only load model files you trust: this one is from your run
    X = rows[features]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        known = [int(c) for c in getattr(model, "classes_", range(proba.shape[1]))]
    else:
        pred = model.predict(X)
        known = list(range(len(classes)))
        proba = [[1.0 if int(p) == k else 0.0 for k in known] for p in pred]
    proba = pd.DataFrame(proba, columns=known).reindex(columns=range(len(classes)),
                                                       fill_value=0.0)
    out = rows.copy()
    out["prediction"] = [classes[i] for i in proba.to_numpy().argmax(axis=1)]
    for i, label in enumerate(classes):
        out["probability_" + str(label)] = proba[i].round(5).to_numpy()
    out.to_csv(dst, index=False)
    print("wrote", len(out), "rows to", dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python predict.py new_rows.csv predictions.csv")
    main(sys.argv[1], sys.argv[2])
'''

OPTIONAL = {"lightgbm": "lightgbm", "xgboost": "xgboost", "scipy": "scipy"}


def _requirements(versions: dict[str, str], source: str) -> str:
    lines = [f"scikit-learn=={versions.get('scikit-learn', '')}".rstrip("="),
             f"pandas=={versions.get('pandas', '')}".rstrip("="),
             f"numpy=={versions.get('numpy', '')}".rstrip("=")]
    for module, dist in OPTIONAL.items():
        if re.search(rf"^\s*(import|from)\s+{module}\b", source, re.M):
            try:
                lines.append(f"{dist}=={metadata.version(dist)}")
            except metadata.PackageNotFoundError:
                lines.append(dist)
    return "\n".join(lines) + "\n"


def _readme(report: dict[str, Any]) -> str:
    real = report.get("real")
    return (
        f"# Your model: {report.get('model')}\n\n"
        f"- Verdict: {report['verdict']['title']}\n"
        f"- Predicts: {report.get('target')} ({report.get('task')})\n"
        f"- Score on hidden data ({report.get('metric')}): "
        f"{'n/a' if real is None else f'{real:.3f}'} (goal {report.get('goal')})\n"
        f"- Uses {len(report.get('features') or [])} columns: "
        f"{', '.join(report.get('features') or [])}\n\n"
        "## Use it\n\n```\npip install -r requirements.txt\n"
        "python predict.py new_rows.csv predictions.csv\n```\n\n"
        "`model.pkl` is a Python pickle. Loading a pickle runs code, so only load model files "
        "you trust. This one was trained by your run, and its code is in "
        "`agent_pipeline.py`.\n\nOpen `report.html` in a browser for the full report; print "
        "it to save a PDF.\n"
    )


def build_package(run_dir: Path) -> bytes:
    """Zip bytes for a run whose client report exists."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "client" / "report.json").read_text(encoding="utf-8"))
    if not report.get("has_model"):
        raise FileNotFoundError("this run has no trained model to download")
    scorecard = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    entries = read_ledger(run_dir / "ledger.jsonl")
    versions = next((e["payload"].get("versions") or {} for e in entries
                     if e["kind"] == "run_started"), {})
    source = scorecard.get("final_source") or ""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(run_dir / "client" / "model.pkl", "model/model.pkl")
        zf.writestr("model/agent_pipeline.py", source)
        zf.writestr("model/predict.py", PREDICT_PY)
        zf.writestr("model/requirements.txt", _requirements(versions, source))
        zf.writestr("model/features.json", json.dumps(report["features"], indent=2))
        zf.writestr("model/classes.json", json.dumps(report["classes"], indent=2))
        zf.writestr("model/README.md", _readme(report))
        zf.writestr("model/report.html", render_report_html(report))
    return buf.getvalue()


__all__ = ["PREDICT_PY", "build_package"]
