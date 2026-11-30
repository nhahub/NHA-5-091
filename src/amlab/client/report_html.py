"""A standalone, printable HTML report of one run (no scripts, no external files)."""

from __future__ import annotations

from html import escape
from typing import Any

CSS = """
:root{color-scheme:light;--ink:#1d1d1f;--sub:#6e6e73;--line:#e5e5ea;--soft:#f5f5f7;
--ok:#1a7f37;--warn:#9a6700;--bad:#c62828;--blue:#0071e3}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 -apple-system,BlinkMacSystemFont,
"SF Pro Text","Segoe UI",system-ui,sans-serif;color:var(--ink);background:#fff}
main{max-width:860px;margin:0 auto;padding:48px 32px}
h1{font-size:34px;line-height:1.1;letter-spacing:-.02em;margin:4px 0 8px;font-weight:600}
h2{font-size:21px;letter-spacing:-.01em;margin:40px 0 12px;font-weight:600}
.eyebrow{color:var(--sub);font-size:13px;letter-spacing:.02em}
.lede{color:var(--sub);font-size:17px;margin:0 0 24px}
.pill{display:inline-block;padding:3px 12px;border-radius:999px;font-size:13px;font-weight:500}
.success{background:#e8f5ec;color:var(--ok)}.warning{background:#fff5e0;color:var(--warn)}
.danger{background:#fdecec;color:var(--bad)}.neutral{background:var(--soft);color:var(--sub)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.tile{background:var(--soft);border-radius:14px;padding:16px}
.tile .k{color:var(--sub);font-size:13px}.tile .v{font-size:28px;font-weight:600;
letter-spacing:-.02em;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th{color:var(--sub);font-weight:500;text-align:left}th,td{padding:8px 6px;
border-bottom:1px solid var(--line)}
ul{padding-left:20px}li{margin:4px 0}.muted{color:var(--sub)}
@media print{main{padding:0}h2{break-after:avoid}.tile,table{break-inside:avoid}}
"""


def _f(value: Any, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _bars(rows: list[tuple[str, float, str]], width: int = 760, unit: str = "") -> str:
    if not rows:
        return '<p class="muted">Nothing to show.</p>'
    top = max((abs(v) for _, v, _ in rows), default=1.0) or 1.0
    bar_h, gap, label_w = 22, 10, 220
    height = len(rows) * (bar_h + gap)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    for i, (label, value, color) in enumerate(rows):
        y = i * (bar_h + gap)
        w = max(2.0, (width - label_w - 70) * abs(value) / top)
        parts.append(f'<text x="0" y="{y + 16}" font-size="13" fill="#1d1d1f">'
                     f'{escape(label[:32])}</text>'
                     f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="5" '
                     f'fill="{color}"/>'
                     f'<text x="{label_w + w + 8:.1f}" y="{y + 16}" font-size="13" '
                     f'fill="#6e6e73">{value:.3f}{unit}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_report_html(report: dict[str, Any]) -> str:
    v = report["verdict"]
    metric = (report.get("metric") or "score").replace("_", " ")
    exps = report.get("experiments") or []
    model_rows = [(f"{e['id']} · {e['model']}", float(e["score"]),
                   "#34c759" if e["status"] == "ok" else "#ff3b30")
                  for e in exps if e.get("score") is not None]
    imp = [(r["feature"], float(r["drop"]), "#0071e3") for r in
           (report.get("importance") or [])[:12]]
    checks = "".join(
        f"<tr><td>{escape(c['name'])}</td><td><span class='pill "
        f"{'success' if c['status'] == 'pass' else 'danger' if c['status'] == 'fail' else 'warning' if c['status'] == 'suspect' else 'neutral'}'>"  # noqa: E501
        f"{escape(c['status'].replace('_', ' '))}</span></td>"
        f"<td class='muted'>{escape(c['about'])}</td></tr>" for c in report.get("checks") or [])
    blocked = "".join(f"<li>{escape(', '.join(cols))} <span class='muted'>({escape(kind)})"
                      "</span></li>" for kind, cols in (report.get("blocked") or {}).items()
                      if cols) or "<li class='muted'>No columns were blocked.</li>"
    confusion = ""
    if report.get("confusion"):
        classes = report["classes"]
        head = "".join(f"<th>predicted {escape(c)}</th>" for c in classes)
        body = "".join("<tr><th>actual " + escape(classes[i]) + "</th>"
                       + "".join(f"<td>{n}</td>" for n in row) + "</tr>"
                       for i, row in enumerate(report["confusion"]))
        confusion = (f"<h2>Hits and misses on {report.get('n_holdout')} hidden rows</h2>"
                     f"<table><tr><th></th>{head}</tr>{body}</table>")
    reasons = "".join(f"<li>{escape(r)}</li>" for r in v.get("reasons") or [])
    exp_rows = "".join(
        f"<tr><td>{escape(e['id'])}</td><td>{escape(e['model'])}</td>"
        f"<td>{_f(e.get('score'))}</td><td>{e['n_features']}</td>"
        f"<td>{'chosen' if e.get('accepted') else escape(e['status'] or '')}</td></tr>"
        for e in exps)
    cost = report.get("cost") or {}
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Model report: {escape(str(report.get('target')))}</title><style>{CSS}</style></head>
<body><main>
<div class="eyebrow">Model report · predicts {escape(str(report.get('target')))}</div>
<h1>{escape(v['title'])}</h1>
<p class="lede"><span class="pill {escape(v['tone'])}">{escape(report.get('model') or '')}
</span> uses {len(report.get('features') or [])} columns.</p>
<div class="tiles">
<div class="tile"><div class="k">Promised {escape(metric)}</div>
<div class="v">{_f(report.get('promised'))}</div></div>
<div class="tile"><div class="k">Real, on hidden data</div>
<div class="v">{_f(report.get('real'))}</div></div>
<div class="tile"><div class="k">Your goal</div><div class="v">{_f(report.get('goal'), 2)}</div>
</div>
<div class="tile"><div class="k">Experiments</div><div class="v">{len(exps)}</div></div>
</div>
<ul>{reasons}</ul>
<h2>Models compared</h2>{_bars(model_rows)}
<table><tr><th>Experiment</th><th>Model</th><th>{escape(metric)}</th><th>Columns</th>
<th>Outcome</th></tr>{exp_rows}</table>
<h2>What drives predictions</h2>
<p class="muted">How much the hidden-data score drops when one column is shuffled.</p>
{_bars(imp)}
{confusion}
<h2>Trust checks</h2><table>{checks}</table>
<h2>Blocked columns</h2><ul>{blocked}</ul>
<p class="muted">Run {escape(str(report.get('run')))} · {cost.get('tokens', 0)} AI tokens ·
{cost.get('minutes', 0)} minutes.</p>
</main></body></html>"""


__all__ = ["render_report_html"]
