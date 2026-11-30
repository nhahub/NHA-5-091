/* Small SVG charts for the amlab client app. No dependencies; colors are CSS variables so
   every chart follows light and dark mode. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  function s(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null) continue;
      if (k === "text") node.textContent = v;
      else node.setAttribute(k, v);
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function svg(container, width, height, label) {
    container.innerHTML = "";
    const root = s("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img",
                            "aria-label": label || "chart", preserveAspectRatio: "xMidYMid meet" });
    container.appendChild(root);
    return root;
  }

  const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "n/a"
    : Number(v).toFixed(d);

  function niceRange(values, pad = 0.08) {
    const finite = values.filter((v) => Number.isFinite(v));
    if (!finite.length) return [0, 1];
    let lo = Math.min(...finite), hi = Math.max(...finite);
    if (lo === hi) { lo -= 0.05; hi += 0.05; }
    const span = hi - lo;
    return [lo - span * pad, hi + span * pad];
  }

  /* --- tooltip: one shared element, positioned at the pointer */
  const tip = () => document.getElementById("tooltip");
  document.addEventListener("pointermove", (e) => {
    const t = e.target.closest && e.target.closest("[data-tip]");
    const el = tip();
    if (!el) return;
    if (t) {
      el.textContent = t.getAttribute("data-tip");
      el.style.left = e.clientX + "px";
      el.style.top = e.clientY + "px";
      el.classList.add("on");
    } else {
      el.classList.remove("on");
    }
  });

  /* Column chart: one bar per item, optional goal line. Used for the live leaderboard. */
  function columns(container, opts) {
    const items = opts.items || [];
    const W = 720, H = opts.height || 240, L = 44, R = 12, T = 14, B = 30;
    const root = svg(container, W, H, opts.label);
    const values = items.map((i) => i.value).concat(opts.goal !== undefined ? [opts.goal] : []);
    const [lo, hi] = opts.range || niceRange(values.length ? values : [0, 1]);
    const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo || 1));
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4;
      s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, root);
      s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", text: fmt(v, 2) }, root);
    }
    const n = Math.max(items.length, opts.slots || 0, 1);
    const slot = (W - L - R) / n;
    const bw = Math.min(46, slot * 0.6);
    items.forEach((item, i) => {
      const x = L + slot * i + (slot - bw) / 2;
      const v = Number.isFinite(item.value) ? item.value : lo;
      const top = y(v), base = y(lo);
      const bar = s("rect", { x, y: base, width: bw, height: 0, rx: 6,
                              style: `fill:${item.color};transition:y .6s var(--spring),height .6s var(--spring)`,
                              "data-tip": item.tip || `${item.label}: ${fmt(item.value)}` }, root);
      if (item.dashed) bar.setAttribute("style", bar.getAttribute("style") +
        ";stroke:var(--ink);stroke-width:1.5;stroke-dasharray:4 3");
      requestAnimationFrame(() => { bar.setAttribute("y", top); bar.setAttribute("height", Math.max(base - top, 2)); });
      s("text", { x: x + bw / 2, y: H - 10, "text-anchor": "middle", text: item.label }, root);
      if (item.badge) s("text", { x: x + bw / 2, y: top - 6, "text-anchor": "middle",
                                  style: "fill:var(--ink);font-weight:600", text: item.badge }, root);
    });
    if (opts.goal !== undefined && opts.goal !== null) {
      s("line", { x1: L, x2: W - R, y1: y(opts.goal), y2: y(opts.goal), class: "goal" }, root);
      s("text", { x: W - R, y: y(opts.goal) - 6, "text-anchor": "end", text: `goal ${fmt(opts.goal, 2)}` }, root);
    }
    return root;
  }

  /* Horizontal bars with labels on the left. Used for importance and single-column signal. */
  function hbars(container, opts) {
    const items = opts.items || [];
    const row = 30, W = 720, L = opts.labelWidth || 190, R = 70;
    const H = Math.max(items.length * row, row);
    const root = svg(container, W, H, opts.label);
    const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
    items.forEach((item, i) => {
      const y = i * row;
      const w = Math.max(2, (W - L - R) * Math.abs(item.value) / max);
      s("text", { x: 0, y: y + 19, style: "fill:var(--ink)", text: item.label.length > 26 ? item.label.slice(0, 25) + "…" : item.label }, root);
      s("rect", { x: L, y: y + 6, width: w, height: 18, rx: 5, style: `fill:${item.color || "var(--blue)"}`,
                  "data-tip": item.tip || `${item.label}: ${fmt(item.value)}` }, root);
      s("text", { x: L + w + 8, y: y + 19, text: item.text || fmt(item.value) }, root);
    });
    return root;
  }

  /* Line chart on a unit square (ROC, precision-recall, capture curve). */
  function lines(container, opts) {
    const W = 360, H = 300, L = 42, R = 12, T = 12, B = 36;
    const root = svg(container, W, H, opts.label);
    const x = (v) => L + (W - L - R) * v;
    const y = (v) => T + (H - T - B) * (1 - v);
    for (let k = 0; k <= 4; k++) {
      const v = k / 4;
      s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, root);
      s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", text: v.toFixed(2) }, root);
      s("text", { x: x(v), y: H - 18, "text-anchor": "middle", text: v.toFixed(2) }, root);
    }
    if (opts.xLabel) s("text", { x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle", text: opts.xLabel }, root);
    if (opts.diagonal) s("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), class: "goal" }, root);
    for (const series of opts.series) {
      const d = series.points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
      if (series.fill) s("path", { d: `${d}L${x(series.points.at(-1)[0])},${y(0)}L${x(series.points[0][0])},${y(0)}Z`,
                                   style: `fill:${series.color};opacity:.1` }, root);
      s("path", { d, style: `fill:none;stroke:${series.color};stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round` +
                  (series.dash ? ";stroke-dasharray:5 4" : "") }, root);
    }
    if (opts.marker) {
      const m = s("circle", { cx: x(opts.marker[0]), cy: y(opts.marker[1]), r: 6,
                              style: "fill:var(--blue);stroke:var(--surface);stroke-width:2.5" }, root);
      m.setAttribute("data-tip", opts.markerTip || "");
    }
    return root;
  }

  /* Overlapping histograms of predicted scores per true class, with a threshold marker. */
  function histogram(container, opts) {
    const W = 720, H = 200, L = 36, R = 12, T = 10, B = 30;
    const root = svg(container, W, H, opts.label);
    const edges = opts.edges;
    const n = edges.length - 1;
    const max = Math.max(...opts.series.flatMap((sr) => sr.counts), 1);
    const bw = (W - L - R) / n;
    const y = (v) => T + (H - T - B) * (1 - v / max);
    opts.series.forEach((sr, k) => {
      sr.counts.forEach((c, i) => {
        const inset = k ? bw * 0.18 : 0;
        s("rect", { x: L + i * bw + 1 + inset, y: y(c), width: Math.max(bw - 2 - inset * 2, 1),
                    height: Math.max(y(0) - y(c), 0), rx: 3,
                    style: `fill:${sr.color};opacity:${k ? 0.9 : 0.45}`,
                    "data-tip": `${sr.label}: ${c} rows with score ${edges[i].toFixed(2)}–${edges[i + 1].toFixed(2)}` }, root);
      });
    });
    for (let k = 0; k <= 4; k++) s("text", { x: L + (W - L - R) * k / 4, y: H - 10, "text-anchor": "middle", text: (k / 4).toFixed(2) }, root);
    if (opts.marker !== undefined) {
      const mx = L + (W - L - R) * opts.marker;
      s("line", { x1: mx, x2: mx, y1: T, y2: H - B, style: "stroke:var(--ink);stroke-width:2" }, root);
      s("text", { x: mx + 6, y: T + 12, style: "fill:var(--ink)", text: `flag at ${opts.marker.toFixed(2)}` }, root);
    }
    return root;
  }

  /* Tiny inline chart for a column card: histogram bars or top-value bars. */
  function spark(col) {
    let counts = [];
    if (col.histogram && col.histogram.counts.length) counts = col.histogram.counts;
    else if (col.top) counts = col.top.counts.concat(col.top.other ? [col.top.other] : []);
    if (!counts.length) return "";
    const max = Math.max(...counts, 1), W = 200, H = 44, gap = 2;
    const bw = (W - gap * (counts.length - 1)) / counts.length;
    const color = col.histogram ? "var(--blue)" : "var(--violet)";
    const bars = counts.map((c, i) => {
      const h = Math.max(2, (H - 2) * c / max);
      const label = col.top ? (col.top.values[i] ?? "other") : "";
      return `<rect x="${(i * (bw + gap)).toFixed(1)}" y="${(H - h).toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="2" style="fill:${color};opacity:.85" data-tip="${label ? escapeAttr(label) + ": " : ""}${c} rows"/>`;
    }).join("");
    return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">${bars}</svg>`;
  }

  function escapeAttr(v) {
    return String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  /* Confusion matrix as an HTML table; intensity follows the share of each actual row. */
  function heat(container, classes, matrix) {
    const rows = matrix.map((row, i) => {
      const total = row.reduce((a, b) => a + b, 0) || 1;
      const cells = row.map((n, j) => {
        const share = n / total;
        const good = i === j;
        const bg = good ? `color-mix(in srgb, var(--green) ${Math.round(share * 85)}%, var(--fill))`
                        : `color-mix(in srgb, var(--red) ${Math.round(share * 85)}%, var(--fill))`;
        const ink = share > 0.55 ? "#fff" : "var(--ink)";
        return `<td style="background:${bg};color:${ink}" data-tip="actual ${escapeAttr(classes[i])}, predicted ${escapeAttr(classes[j])}: ${n} rows (${Math.round(share * 100)}%)">${n}</td>`;
      }).join("");
      return `<tr><th>actual ${escapeAttr(classes[i])}</th>${cells}</tr>`;
    }).join("");
    const head = classes.map((c) => `<th style="text-align:center">predicted ${escapeAttr(c)}</th>`).join("");
    container.innerHTML = `<div class="scroll-x"><table class="heat"><tr><th></th>${head}</tr>${rows}</table></div>`;
  }

  window.Charts = { columns, hbars, lines, histogram, spark, heat, fmt, escapeAttr };
})();
