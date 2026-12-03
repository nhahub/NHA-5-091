/* amlab client app: upload → goal → review → live build → results. Vanilla JS, no build. */
(function () {
  "use strict";
  const $app = document.getElementById("app");
  const C = window.Charts;
  const h = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "n/a" : Number(v).toFixed(d);
  const pct = (v, d = 0) => (v === null || v === undefined) ? "n/a" : `${(v * 100).toFixed(d)}%`;
  const effortLine = (e) => `About ${e.minutes_low}–${e.minutes_high} min · ~${Math.round(e.tokens / 1000)}k AI tokens (${pct(e.allowance_share, 1)} of the daily free allowance)`;
  const metricName = (m) => ({ roc_auc: "ROC AUC", accuracy: "accuracy", balanced_accuracy: "balanced accuracy",
    f1_macro: "F1 (macro)", top_k_accuracy: "top-k accuracy", log_loss: "log loss" }[m] || m || "score");
  const timers = new Set();
  /* Binary labels like 0/1 or false/true read badly in sentences: name them after the target. */
  function namer(r) {
    const cls = r.classes || [];
    const flags = cls.length === 2 && ["0,1", "false,true", "no,yes", "n,y"].includes(cls.map((c) => String(c).toLowerCase()).join(","));
    return (label) => {
      if (!flags) return String(label);
      return String(label) === String(cls[1]) ? String(r.target) : `not ${r.target}`;
    };
  }
  let routeToken = 0;

  const ICON = {
    upload: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    x: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
    bang: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M12 6v8M12 18.5v.5"/></svg>',
    dash: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M7 12h10"/></svg>',
    download: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v12M7 11l5 5 5-5M5 20h14"/></svg>',
    share: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V3M8 7l4-4 4 4"/><path d="M5 12v7a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-7"/></svg>',
    redo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/></svg>',
    split: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="4" y="5" width="16" height="14" rx="2"/><path d="M14 5v14"/></svg>',
    shield: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z"/></svg>',
    bulb: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z"/></svg>',
    flask: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3"/></svg>',
    alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 8v5M12 16.5v.5"/><circle cx="12" cy="12" r="9"/></svg>',
    eye: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>',
    user: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6"/></svg>',
    lock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>',
    flag: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 21V4M5 4h11l-2 4 2 4H5"/></svg>',
  };

  /* ---------------------------------------------------------------- plumbing */
  async function api(path, opts = {}) {
    const init = { ...opts };
    if (opts.json !== undefined) {
      init.method = init.method || "POST";
      init.headers = { "Content-Type": "application/json" };
      init.body = JSON.stringify(opts.json);
    }
    const res = await fetch(path, init);
    if (!res.ok) {
      let msg = `${res.status}`;
      try { const body = await res.json(); msg = body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : msg; } catch (_) { /* not json */ }
      const err = new Error(msg); err.status = res.status; throw err;
    }
    return opts.raw ? res : res.json();
  }

  function toast(text) {
    const t = document.createElement("div");
    t.className = "toast"; t.textContent = text; document.body.appendChild(t);
    setTimeout(() => t.remove(), 2600);
  }

  function every(ms, fn) { const id = setInterval(fn, ms); timers.add(id); return id; }
  function clearTimers() { for (const id of timers) clearInterval(id); timers.clear(); }

  function busy(btn, on, label) {
    if (!btn) return;
    if (on) { btn.dataset.label = btn.innerHTML; btn.setAttribute("aria-busy", "true"); if (label) btn.textContent = label; }
    else { btn.removeAttribute("aria-busy"); if (btn.dataset.label) btn.innerHTML = btn.dataset.label; }
  }

  function setNav(name) {
    document.querySelectorAll("[data-nav]").forEach((a) => {
      if (a.dataset.nav === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
  }

  function view(html) { $app.innerHTML = `<div class="view">${html}</div>`; window.scrollTo({ top: 0 }); }

  window.addEventListener("scroll", () => {
    document.getElementById("toolbar").style.setProperty("--edge", window.scrollY > 4 ? "1" : "0");
  }, { passive: true });

  function dropZone(el, onFile, accept = ".csv") {
    const input = document.createElement("input");
    input.type = "file"; input.accept = accept; input.hidden = true;
    el.appendChild(input);
    el.addEventListener("click", () => input.click());
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => input.files[0] && onFile(input.files[0]));
    el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("over"); });
    el.addEventListener("dragleave", () => el.classList.remove("over"));
    el.addEventListener("drop", (e) => { e.preventDefault(); el.classList.remove("over"); if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); });
  }

  const TONE_ICON = { success: ICON.check, danger: ICON.x, warning: ICON.bang };
  function checklistHtml(checks) {
    return `<ul class="checks">${checks.map((c) => `
      <li class="${h(c.status)}"><span class="mark">${c.status === "pass" ? ICON.check : c.status === "fail" ? ICON.x : c.status === "suspect" ? ICON.bang : c.status === "not_applicable" ? ICON.dash : ""}</span>
      <div><b>${h(c.name)}</b>${c.status === "not_applicable" ? ' <span class="muted small">· not needed here</span>' : ""}
      <div class="about">${h(c.about)}</div></div></li>`).join("")}</ul>`;
  }

  function timelineHtml(items, limit) {
    const list = limit ? items.slice(-limit) : items;
    return `<ul class="timeline">${list.map((t) => `
      <li class="${h(t.tone)}"><span class="ic">${ICON[t.icon] || ICON.flag}</span>
      <div><div>${h(t.text)}</div>${t.detail ? `<div class="detail">${h(t.detail)}</div>` : ""}
      <div class="when">${t.ts ? new Date(t.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : ""}</div></div></li>`).join("")}</ul>`;
  }

  function experimentBars(exps, goal) {
    return exps.filter((e) => e.score !== null && e.score !== undefined).map((e) => ({
      label: e.id.replace("exp-", "#"), value: e.score,
      color: e.status === "ok" ? (e.accepted ? "var(--green)" : "color-mix(in srgb, var(--green) 55%, var(--fill-2))") : e.status === "rejected" ? "var(--red)" : "var(--fill-2)",
      dashed: e.status === "rejected", badge: e.accepted ? "chosen" : "",
      tip: `${e.id} · ${e.model}: ${fmt(e.score)}${e.status === "rejected" ? " · rejected" : ""}`,
    }));
  }

  /* ---------------------------------------------------------------- new model flow */
  const draft = { step: "data", dataset: null, profile: null, preview: null, prompt: "", resp: null,
                  form: null, preset: "balanced", expCap: null, approve: false, assist: false };

  function stepper() {
    const steps = [["data", "Your data"], ["goal", "Your goal"], ["review", "Confirm"]];
    const at = steps.findIndex(([k]) => k === draft.step);
    return `<div class="stepper">${steps.map(([k, label], i) =>
      `<span class="${i === at ? "on" : i < at ? "done" : ""}">${i + 1}. ${h(label)}</span>`).join("")}</div>`;
  }

  async function newView() {
    setNav("new");
    if (draft.step === "goal" && draft.dataset) return goalStep();
    if (draft.step === "review" && draft.resp) return reviewStep();
    draft.step = "data";
    view(`${stepper()}
      <p class="eyebrow">New model</p>
      <h1 class="title">Turn a spreadsheet into a model you can trust.</h1>
      <p class="lede">Drop in a CSV and say what you want to predict. An AI agent tries several models, and nine automatic checks reject any that cheat. You get the model, a report, and the evidence.</p>
      <div class="drop" id="drop" tabindex="0" role="button" aria-label="Upload a CSV file">
        <div class="icon">${ICON.upload}</div><b>Drop a CSV file here</b>
        <span class="muted">or click to choose one · up to 50 MB</span></div>
      <p class="error-text" id="uploadError" hidden></p>
      <div id="health"></div>
      <h2 class="section" id="pastTitle" hidden>Or use a file you've added before</h2>
      <div class="card" id="past" hidden><div class="list" id="pastList"></div></div>`);
    dropZone(document.getElementById("drop"), uploadFile);
    try {
      const { datasets } = await api("/api/client/datasets");
      if (datasets.length) {
        document.getElementById("pastTitle").hidden = false;
        document.getElementById("past").hidden = false;
        document.getElementById("pastList").innerHTML = datasets.map((d) => `
          <div class="row link" data-name="${h(d.name)}" tabindex="0" role="button">
            <div class="grow"><div class="name">${h(d.name)}</div>
            <div class="muted small">${d.columns.length} columns · ${(d.size / 1024).toFixed(0)} KB</div></div>
            <span class="btn small">Use</span></div>`).join("");
        document.querySelectorAll("#pastList .row").forEach((r) => r.addEventListener("click", () => pickDataset(r.dataset.name)));
      }
    } catch (e) { /* read-only mode or no folder */ }
    if (draft.dataset && draft.profile) renderHealth();
  }

  async function uploadFile(file) {
    const err = document.getElementById("uploadError");
    err.hidden = true;
    const zone = document.getElementById("drop");
    zone.querySelector("b").textContent = `Reading ${file.name}…`;
    const body = new FormData(); body.append("file", file);
    try {
      const out = await api("/api/client/upload", { method: "POST", body });
      await pickDataset(out.name);
      toast(`Added ${out.name}`);
    } catch (e) {
      err.textContent = e.message; err.hidden = false;
      zone.querySelector("b").textContent = "Drop a CSV file here";
    }
  }

  async function pickDataset(name) {
    const out = await api(`/api/client/datasets/${encodeURIComponent(name)}/profile`);
    Object.assign(draft, { dataset: name, profile: out.profile, preview: out.preview, resp: null });
    renderHealth();
    document.getElementById("health").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  }

  function renderHealth() {
    const p = draft.profile;
    const cells = p.columns.reduce((a, c) => a + c.missing, 0) / Math.max(p.columns.length, 1);
    const warnings = p.warnings.length ? p.warnings.map((w) =>
      `<div class="notice ${w.level === "warning" ? "warning" : ""}"><span class="dot"></span><div>${h(w.text)}</div></div>`).join("")
      : `<div class="notice success"><span class="dot"></span><div>No problems found in the columns themselves.</div></div>`;
    const head = draft.preview.columns.map((c) => `<th>${h(c)}</th>`).join("");
    const cell = (v) => typeof v === "number" && !Number.isInteger(v) ? String(Number(v.toPrecision(5))) : String(v);
    const rows = draft.preview.rows.map((r) => `<tr>${r.map((v) => `<td class="${typeof v === "number" ? "num" : ""}">${v === null ? '<span class="muted">empty</span>' : h(cell(v).slice(0, 40))}</td>`).join("")}</tr>`).join("");
    document.getElementById("health").innerHTML = `
      <h2 class="section">${h(draft.dataset)}</h2>
      <p class="section-sub">A quick health check before any training. Nothing has been sent to the AI yet.</p>
      <div class="tiles">
        <div class="tile"><div class="k">Rows</div><div class="v">${p.n_rows.toLocaleString()}</div></div>
        <div class="tile"><div class="k">Columns</div><div class="v">${p.n_columns}</div></div>
        <div class="tile"><div class="k">Empty cells</div><div class="v">${pct(cells, 1)}</div></div>
        <div class="tile"><div class="k">Duplicate rows</div><div class="v">${p.duplicate_rows}</div></div>
      </div>
      <div style="margin:16px 0">${warnings}</div>
      <div class="card" style="padding:8px 12px"><div class="scroll-x"><table><tr>${head}</tr>${rows}</table></div></div>
      <h3 style="margin-top:28px">Columns</h3>
      <div class="columns">${p.columns.map((c) => `
        <div class="colcard"><div class="top"><span class="n" title="${h(c.name)}">${h(c.name)}</span><span class="t">${h(c.kind)}</span></div>
        ${C.spark(c)}
        <div class="flags">
          ${c.missing ? `<span class="pill ${c.missing >= .3 ? "warning" : "neutral"}">${pct(c.missing)} empty</span>` : ""}
          ${c.id_like ? '<span class="pill info">ID-like</span>' : ""}
          ${c.date_like ? '<span class="pill info">date</span>' : ""}
          ${c.constant ? '<span class="pill neutral">one value</span>' : ""}
          <span class="muted small">${c.unique.toLocaleString()} distinct</span>
        </div></div>`).join("")}</div>
      <div class="actions" style="margin-top:28px"><button class="btn primary" id="toGoal">Continue</button></div>`;
    document.getElementById("toGoal").addEventListener("click", () => { draft.step = "goal"; goalStep(); });
  }

  function goalStep() {
    draft.step = "goal";
    const candidates = draft.profile.columns.filter((c) => c.unique >= 2 && c.unique <= 12 && !c.id_like).slice(-4).reverse();
    view(`${stepper()}
      <p class="eyebrow">${h(draft.dataset)}</p>
      <h1 class="title">What should the model predict?</h1>
      <p class="lede">Describe it the way you'd tell a colleague. The settings are drafted for you to check next.</p>
      <div class="card">
        <label class="field" for="prompt">Your goal
          <textarea id="prompt" placeholder="Predict which customers will cancel next month">${h(draft.prompt)}</textarea></label>
        <div class="chips" style="margin-top:12px">${candidates.map((c) =>
          `<button class="chip suggest" data-text="Predict ${h(c.name)}">Predict ${h(c.name)}</button>`).join("")}</div>
        <div class="actions" style="margin-top:20px">
          <button class="btn primary" id="draftBtn">Draft my settings</button>
          <button class="btn ghost" id="back">Back to the data</button></div>
        <p class="error-text" id="draftError" hidden></p>
      </div>`);
    const prompt = document.getElementById("prompt");
    prompt.focus();
    document.querySelectorAll(".chip.suggest").forEach((b) => b.addEventListener("click", () => { prompt.value = b.dataset.text; prompt.focus(); }));
    document.getElementById("back").addEventListener("click", () => { draft.step = "data"; newView(); });
    document.getElementById("draftBtn").addEventListener("click", async (e) => {
      draft.prompt = prompt.value.trim();
      draft.metricChosen = false;
      const err = document.getElementById("draftError");
      if (!draft.prompt) { err.textContent = "Describe what to predict first."; err.hidden = false; return; }
      busy(e.currentTarget, true, "Drafting…");
      try {
        await runDraft();
        reviewStep();
      } catch (ex) { err.textContent = ex.message; err.hidden = false; busy(e.currentTarget, false); }
    });
    prompt.addEventListener("input", () => { document.getElementById("draftError").hidden = true; });
  }

  async function runDraft(target) {
    const resp = await api("/api/client/draft", { json: { dataset: draft.dataset, prompt: draft.prompt, target: target || null } });
    draft.resp = resp;
    const d = resp.draft;
    draft.form = {
      target: d.target, task: d.task, metric: d.metric, top_k: d.top_k, success_threshold: d.success_threshold,
      unavailable: new Set(d.unavailable.map((u) => u.column)), reasons: Object.fromEntries(d.unavailable.map((u) => [u.column, u.reason])),
      time_column: d.time_column || "", group_column: d.group_column || "",
    };
  }

  const METRICS = { binary: ["roc_auc", "accuracy", "balanced_accuracy", "f1_macro"],
                    multiclass: ["balanced_accuracy", "accuracy", "f1_macro", "top_k_accuracy", "roc_auc"] };

  function reviewStep() {
    draft.step = "review";
    const r = draft.resp, f = draft.form, d = r.draft;
    if (!draft.expCap) draft.expCap = r.effort.default;
    const targets = draft.profile.columns.filter((c) => c.unique >= 2 && c.unique <= 50).map((c) => c.name);
    if (!targets.includes(f.target)) targets.unshift(f.target);
    const others = r.columns.filter((c) => c !== f.target);
    const tr = r.target_report;
    const classes = tr ? tr.classes : [];
    /* One wording for every metric: the drafted one keeps the reason it was picked. */
    const metricWhy = (m) => {
      const name = metricName(m).replace(/^./, (c) => c.toUpperCase());
      if (m === d.metric && d.why.metric) return d.why.metric.replace(/^[a-z_ ]+:/i, `${name}:`);
      const help = (r.metric_help || {})[m];
      return help ? `${name}: ${help}.` : "";
    };
    const balance = classes.map((c, i) => `<i style="width:${(c.share * 100).toFixed(2)}%;background:${["var(--blue)", "var(--violet)", "var(--green)", "var(--amber)", "var(--red)"][i % 5]}" data-tip="${h(c.label)}: ${c.count} rows (${pct(c.share, 1)})"></i>`).join("");
    view(`${stepper()}
      <p class="eyebrow">${h(draft.dataset)} · ${d.source === "ai" ? "drafted by AI from your goal" : "drafted from your data"}</p>
      <h1 class="title">Check the settings.</h1>
      <p class="lede">${h(d.summary || "Everything below was suggested. Change anything that doesn't match how your data works.")}</p>
      ${!r.supported ? `<div class="notice danger"><span class="dot"></span><div>The chosen column has too many distinct values. This version predicts categories (2 to 50 of them), not numbers.</div></div>` : ""}
      <div class="grid two">
        <div class="card">
          <label class="field">Column to predict <select id="target">${targets.map((t) => `<option ${t === f.target ? "selected" : ""}>${h(t)}</option>`).join("")}</select>
            <span class="hint">${h(d.why.target)}</span></label>
          ${tr ? `<div style="margin-top:16px"><div class="small muted">${tr.n_classes} classes${tr.imbalance_ratio >= 3 ? ` · the largest is ${tr.imbalance_ratio}× the smallest` : ""}</div>
            <div class="progress" style="height:12px;display:flex;gap:2px;margin-top:8px;background:transparent">${balance}</div>
            <div class="legend" style="margin-top:8px">${classes.slice(0, 6).map((c, i) => `<span><i style="background:${["var(--blue)", "var(--violet)", "var(--green)", "var(--amber)", "var(--red)"][i % 5]}"></i>${h(c.label)} ${pct(c.share)}</span>`).join("")}</div></div>` : ""}
        </div>
        <div class="card">
          <div class="field">How to judge it
            <div class="segmented" id="metric">${METRICS[f.task].map((m) => `<button type="button" data-m="${m}" aria-pressed="${m === f.metric}">${h(metricName(m))}</button>`).join("")}</div>
            <span class="hint" id="metricWhy">${h(metricWhy(f.metric))}</span></div>
          <div class="field" id="topkWrap" style="margin-top:12px" ${f.metric === "top_k_accuracy" ? "" : "hidden"}>Top guesses that count
            <input type="number" id="topk" min="1" max="10" value="${f.top_k || 2}"></div>
          <label class="field" style="margin-top:16px">Goal: <span id="goalOut" class="num">${fmt(f.success_threshold, 2)}</span>
            <input type="range" id="goal" min="0.3" max="0.99" step="0.01" value="${f.success_threshold}">
            <span class="hint">${h(d.why.success_threshold)}</span></label>
        </div>
      </div>
      <h2 class="section">Columns the model must not use</h2>
      <p class="section-sub">Block anything that's only known after the outcome, or that a model shouldn't rely on. Tap a column to block or allow it.</p>
      <div class="card">
        <div class="chips" id="blocked">${others.map((c) => `<button type="button" class="chip" data-c="${h(c)}" aria-pressed="${f.unavailable.has(c)}" ${f.reasons[c] ? `data-tip="${h(f.reasons[c])}"` : ""}>${h(c)}</button>`).join("")}</div>
        <div id="reasons" style="margin-top:16px">${d.unavailable.map((u) => `<div class="notice ${u.source === "screen" ? "warning" : u.source === "id" ? "" : "info"}"><span class="dot"></span><div><b>${h(u.column)}</b> · ${h(u.reason)}</div></div>`).join("")}</div>
      </div>
      <div class="grid two" style="margin-top:16px">
        <div class="card"><label class="field">Date column <select id="timeCol"><option value="">None: split rows at random</option>${others.map((c) => `<option ${c === f.time_column ? "selected" : ""}>${h(c)}</option>`).join("")}</select>
          <span class="hint">${h(d.why.time_column)}</span></label></div>
        <div class="card"><label class="field">Entity column <select id="groupCol"><option value="">None</option>${others.map((c) => `<option ${c === f.group_column ? "selected" : ""}>${h(c)}</option>`).join("")}</select>
          <span class="hint">If the same customer, patient or item appears in several rows, pick its ID so it's never on both the training and the testing side.</span></label></div>
      </div>
      ${tr && tr.signal.length ? `<h2 class="section">How much each column says on its own</h2>
        <p class="section-sub">Balanced accuracy of a tiny model that sees one column. Very high bars are a warning sign: that column may give the answer away.</p>
        <div class="card"><div id="signal"></div></div>` : ""}
      <h2 class="section">How hard should it work?</h2>
      <div class="presets" id="presets">${r.presets.map((p) => `
        <button type="button" class="preset" data-p="${p.id}" aria-pressed="${p.id === draft.preset}">
          <h3>${h(p.title)}</h3><div class="muted small">${h(p.detail)}</div>
          <div class="meta">${effortLine(p.id === "custom" && r.effort.estimates[String(draft.expCap)] ? r.effort.estimates[String(draft.expCap)] : p.estimate)}</div>
        </button>`).join("")}</div>
      <div id="customSlider" style="display: ${draft.preset === 'custom' ? 'block' : 'none'}; margin-top:16px">
        <div class="card">
          <label class="field">Experiment limit: <span id="expCapOut" class="num">${draft.expCap}</span>
            <input type="range" id="expCap" min="${r.effort.min}" max="${r.effort.max}" step="${r.effort.step}" value="${draft.expCap}">
            <span class="hint" id="expCapEstimate">${effortLine(r.effort.estimates[String(draft.expCap)])}</span>
            <span class="hint">A higher limit lets the agent search longer. Rejections count too, so it can stop early when a model is accepted.</span>
          </label>
        </div>
      </div>
      <div class="card" style="margin-top:16px">
        <label class="switch"><input type="checkbox" id="approve" ${draft.approve ? "checked" : ""}><div><b>Let me approve the model</b><span>You see the evidence before a model is accepted and can refuse it. A failed check can't be overruled.</span></div></label>
        <label class="switch"><input type="checkbox" id="assist" ${draft.assist ? "checked" : ""}><div><b>Use practice notes and past runs</b><span>The agent reads curated modeling notes and lessons from earlier runs on similar data.</span></div></label>
      </div>
      <div class="actions" style="margin-top:28px">
        <button class="btn primary" id="start" ${r.supported ? "" : "disabled"}>Build my model</button>
        <button class="btn ghost" id="backGoal">Change the goal</button></div>
      <p class="error-text" id="startError" hidden></p>`);

    if (tr && tr.signal.length) {
      C.hbars(document.getElementById("signal"), { label: "single-column signal", items: tr.signal.slice(0, 10).map((s) => ({
        label: s.column, value: s.strength, text: fmt(s.strength, 2),
        color: tr.shortcuts.some((x) => x.column === s.column) ? "var(--red)" : "var(--blue)" })) });
    }
    document.getElementById("target").addEventListener("change", async (e) => {
      e.target.disabled = true;
      const prev = { ...f, unavailable: new Set(f.unavailable) }, newTarget = e.target.value;
      const timeCol = document.getElementById("timeCol").value, groupCol = document.getElementById("groupCol").value;
      try {
        await runDraft(newTarget);
        const nf = draft.form;
        prev.unavailable.forEach((c) => { if (c !== newTarget && c !== prev.target) nf.unavailable.add(c); });
        nf.time_column = timeCol !== newTarget ? timeCol : "";
        nf.group_column = groupCol !== newTarget ? groupCol : "";
        if (draft.metricChosen && METRICS[nf.task].includes(prev.metric)) {
          nf.metric = prev.metric; nf.success_threshold = prev.success_threshold; nf.top_k = prev.top_k;
        }
        reviewStep();
      } catch (ex) { toast(ex.message); e.target.disabled = false; }
    });
    document.querySelectorAll("#metric button").forEach((b) => b.addEventListener("click", () => {
      f.metric = b.dataset.m;
      document.querySelectorAll("#metric button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      document.getElementById("topkWrap").hidden = f.metric !== "top_k_accuracy";
      document.getElementById("metricWhy").textContent = metricWhy(f.metric);
      draft.metricChosen = true;
    }));
    const goal = document.getElementById("goal");
    goal.addEventListener("input", () => { f.success_threshold = Number(goal.value); document.getElementById("goalOut").textContent = fmt(goal.value, 2); });
    document.querySelectorAll("#blocked .chip").forEach((b) => b.addEventListener("click", () => {
      const on = b.getAttribute("aria-pressed") !== "true";
      b.setAttribute("aria-pressed", on);
      if (on) f.unavailable.add(b.dataset.c); else f.unavailable.delete(b.dataset.c);
    }));
    document.querySelectorAll("#presets .preset").forEach((b) => b.addEventListener("click", () => {
      draft.preset = b.dataset.p;
      document.querySelectorAll("#presets .preset").forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
      // Show slider only for custom preset
      const slider = document.getElementById("customSlider");
      if (slider) slider.style.display = draft.preset === "custom" ? "block" : "none";
    }));
    const expCap = document.getElementById("expCap");
    if (expCap) {
      expCap.addEventListener("input", () => {
        draft.expCap = Number(expCap.value);
        draft.preset = "custom";
        document.querySelectorAll("#presets .preset").forEach((x) => x.setAttribute("aria-pressed", x.dataset.p === "custom" ? "true" : "false"));
        document.getElementById("expCapOut").textContent = draft.expCap;
        const line = effortLine(r.effort.estimates[String(draft.expCap)]);
        document.getElementById("expCapEstimate").textContent = line;
        const meta = document.querySelector('#presets .preset[data-p="custom"] .meta');
        if (meta) meta.textContent = line;
      });
    }
    document.getElementById("backGoal").addEventListener("click", () => goalStep());
    document.getElementById("start").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      busy(btn, true, "Starting…");
      draft.approve = document.getElementById("approve").checked;
      draft.assist = document.getElementById("assist").checked;
      const body = {
        dataset: draft.dataset, target: f.target, task: f.task, metric: f.metric,
        success_threshold: f.success_threshold, top_k: f.metric === "top_k_accuracy" ? Number(document.getElementById("topk").value) : null,
        unavailable_columns: [...f.unavailable].filter((c) => c !== f.target),
        time_column: document.getElementById("timeCol").value || null,
        group_column: document.getElementById("groupCol").value || null,
        preset: draft.preset, approve: draft.approve, assist: draft.assist, prompt: draft.prompt,
        max_experiments: draft.preset === "custom" ? draft.expCap : null,
      };
      try {
        const out = await api("/api/client/runs", { json: body });
        Object.assign(draft, { step: "data", dataset: null, profile: null, resp: null, prompt: "" });
        location.hash = `#/run/${out.key}`;
      } catch (ex) {
        const err = document.getElementById("startError"); err.textContent = ex.message; err.hidden = false; busy(btn, false);
      }
    });
  }

  /* ---------------------------------------------------------------- live build */
  async function runView(key, token) {
    setNav("models");
    view(`<div class="skeleton"></div>`);
    let navigated = false, first = true;
    // The approval the run is waiting for: shown once when it arrives, then kept in a bar with
    // its countdown after "Decide later", and shown again once as a reminder near the end.
    let pending = null;
    const started = Date.now();
    const REMIND_S = 120;
    const leftOf = (p) => Math.max(0, Math.round((p.deadline - Date.now()) / 1000));
    const showApproval = () => {
      if (!pending || pending.dialog || pending.answered) return;
      pending.dialog = openApproval(key, { ...pending.item, seconds_left: leftOf(pending) }, {
        later: () => { if (pending) pending.dialog = null; drawBar(); },
        answered: () => { if (pending) { pending.dialog = null; pending.answered = true; } drawBar(); },
      });
      drawBar();
    };
    const drawBar = () => {
      const bar = document.getElementById("approvalBar");
      if (!bar) return;
      const waiting = pending && !pending.dialog && !pending.answered && leftOf(pending) > 0;
      bar.hidden = !waiting;
      if (!waiting) return;
      const left = leftOf(pending);
      document.getElementById("approvalLeft").textContent =
        `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")} left to decide. With no answer, it counts as refused.`;
      if (left <= REMIND_S && !pending.reminded) { pending.reminded = true; showApproval(); }
    };
    const syncApproval = (s) => {
      const item = (s.approvals || [])[0];
      if (!item || (pending && pending.id !== item.experiment_id)) {
        if (pending && pending.dialog) pending.dialog.close();  // answered elsewhere, or timed out
        pending = null;
      }
      if (item && !pending) {
        pending = { id: item.experiment_id, item, deadline: Date.now() + item.seconds_left * 1000,
                    reminded: item.seconds_left <= REMIND_S, dialog: null, answered: false };
        showApproval();
      }
      drawBar();
    };
    const tick = async () => {
      if (token !== routeToken) return;
      let s;
      try { s = await api(`/api/client/runs/${key}/live`); } catch (e) {
        if (first) view(`<div class="empty"><h1 class="title">Run not found</h1><p class="lede">${h(e.message)}</p><a class="btn" href="#/models">Your models</a></div>`);
        return;
      }
      if (token !== routeToken) return;
      if (first) {
        renderLiveShell(s); first = false;
        document.getElementById("approvalOpen").addEventListener("click", showApproval);
      }
      updateLive(key, s, started);
      syncApproval(s);
      if ((s.state === "finished" && (s.report_ready || s.done)) && !navigated) {
        navigated = true;
        document.getElementById("doneBar").hidden = false;
        setTimeout(() => { if (token === routeToken) location.hash = `#/run/${key}/results`; }, 1400);
      }
    };
    await tick();
    every(2000, tick);
    every(1000, () => { if (token === routeToken) drawBar(); });
  }

  function renderLiveShell(s) {
    const sum = s.summary;
    view(`<div class="live-head"><div class="grow">
        <p class="eyebrow">${[sum.target ? `Predicting ${h(sum.target)}` : "", h(sum.dataset || "")].filter(Boolean).join(" · ") || "Model run"}</p>
        <h1 class="title" style="font-size:clamp(28px,3.6vw,40px)">${h(sum.title)}</h1>
        <div class="actions"><span id="statePill"></span><span class="muted small num" id="elapsed"></span><span class="muted small num" id="tokens"></span></div>
      </div></div>
      <div class="notice success" id="doneBar" hidden style="margin-top:20px"><span class="dot"></span><div>Finished. Opening your results…</div></div>
      <div class="notice warning" id="approvalBar" hidden style="margin-top:20px"><span class="dot"></span>
        <div class="grow"><b>A model is waiting for your approval.</b> <span class="num" id="approvalLeft"></span></div>
        <button class="btn small" id="approvalOpen">Review now</button></div>
      <div id="failBox"></div>
      <div style="margin:24px 0 8px" class="small muted" id="progressText"></div>
      <div class="progress"><i id="progressBar" style="width:0"></i></div>
      <div class="grid two" style="margin-top:24px">
        <div class="card"><h3>Score by experiment</h3>
          <div class="legend"><span><i style="background:var(--green)"></i>passed the checks</span><span><i style="background:var(--red)"></i>rejected</span><span><i style="background:var(--fill-2)"></i>didn't finish</span></div>
          <div id="board"></div><div class="tiles" style="margin-top:14px">
            <div class="tile"><div class="k">Best so far</div><div class="v" id="best">n/a</div></div>
            <div class="tile"><div class="k">Your goal</div><div class="v" id="goal">${fmt(s.goal ?? sum.goal, 2)}</div></div></div></div>
        <div class="card"><h3>Trust checks</h3><div id="checks"></div></div>
      </div>
      <h2 class="section">What's happening</h2>
      <div class="card"><div id="timeline"><p class="muted">Starting the run…</p></div></div>`);
  }

  const STATE = { running: ["Building", "info live"], finishing: ["Writing your report", "info live"],
                  finished: ["Finished", "success"], failed: ["Stopped with an error", "danger"], stopped: ["Stopped", "warning"] };

  function updateLive(key, s, started) {
    const [label, tone] = STATE[s.state] || [s.state, "neutral"];
    document.getElementById("statePill").innerHTML = `<span class="pill ${tone}">${h(label)}</span>`;
    const t0 = s.started ? Date.parse(s.started) : started;
    const t1 = s.state === "running" || s.state === "finishing" ? Date.now() : (s.last ? Date.parse(s.last) : Date.now());
    const secs = Math.max(0, Math.round((t1 - t0) / 1000));
    document.getElementById("elapsed").textContent = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
    document.getElementById("tokens").textContent = s.tokens ? `· ${Math.round(s.tokens / 1000)}k AI tokens` : "";
    const n = (s.experiments || []).length, max = s.max_experiments || 8;
    document.getElementById("progressText").textContent = `${n} of up to ${max} experiments`;
    document.getElementById("progressBar").style.width = `${Math.min(100, (s.done ? 100 : n / max * 100))}%`;
    document.getElementById("best").textContent = fmt(s.best);
    // The ledger may not exist on the first polls; the goal the person typed is known at once.
    const goal = s.goal ?? (s.summary || {}).goal;
    document.getElementById("goal").textContent = fmt(goal, 2);
    const bars = experimentBars(s.experiments || [], goal);
    const board = document.getElementById("board");
    if (board.dataset.n !== String(bars.length)) {
      board.dataset.n = String(bars.length);
      if (bars.length) C.columns(board, { items: bars, goal, slots: Math.min(max, 8), label: "score by experiment", height: 220 });
      else board.innerHTML = '<p class="muted">The first experiment is being planned.</p>';
    }
    if (s.checks && s.checks.length) document.getElementById("checks").innerHTML = checklistHtml(s.checks);
    const tl = document.getElementById("timeline");
    if (s.timeline && s.timeline.length && tl.dataset.n !== String(s.timeline.length)) {
      tl.dataset.n = String(s.timeline.length);
      tl.innerHTML = timelineHtml(s.timeline.slice().reverse());
    }
    if ((s.state === "failed" || s.state === "stopped") && !document.getElementById("failBox").innerHTML) {
      const err = s.error || {};
      const title = err.title || "The run stopped before finishing";
      const message = err.message || "Open the technical details or try again.";
      const detail = (s.console || "").split("\n").slice(-14).join("\n");
      document.getElementById("failBox").innerHTML = `<div class="notice danger" style="margin-top:20px"><span class="dot"></span><div>
        <b>${h(title)}.</b> ${h(message)}${s.state === "failed" ? " Nothing was accepted." : ""}
        ${detail ? `<details style="margin-top:10px"><summary class="small">Technical details</summary><pre class="code" style="margin-top:8px">${h(detail)}</pre></details>` : ""}
        <button class="btn small" id="retry" style="margin-top:8px">Try again</button></div></div>`;
      document.getElementById("retry").addEventListener("click", () => rerun(key, {}));
    }
  }

  function openApproval(key, item, on) {
    const r = item.request;
    const failed = (r.gates || []).filter((g) => g.status !== "pass" && g.status !== "not_applicable");
    const scrim = document.createElement("div");
    scrim.className = "scrim";
    scrim.innerHTML = `<div class="sheet" role="dialog" aria-modal="true" aria-labelledby="apTitle">
      <p class="eyebrow">Your approval · <span id="apLeft" class="num"></span></p>
      <h2 class="section" id="apTitle" style="margin-top:0">Accept this ${h(/model$/i.test(item.model || "model") ? (item.model || "model").toLowerCase() : `${item.model.toLowerCase()} model`)}?</h2>
      <p class="muted small" style="margin:-8px 0 12px">Experiment ${h(r.experiment_id.replace("exp-", ""))}. Approve to finish the run with it, or refuse and tell the agent what to change.</p>
      <div class="tiles"><div class="tile"><div class="k">${h(metricName(r.metric))} (cross-validation)</div><div class="v">${fmt(r.score)}</div></div>
        <div class="tile"><div class="k">Columns used</div><div class="v">${(r.features || []).length}</div></div>
        <div class="tile"><div class="k">Checks with notes</div><div class="v">${failed.length}</div></div></div>
      <p class="muted small" style="margin-top:12px">${h((r.features || []).join(", "))}</p>
      ${r.critic ? `<div class="notice info" style="margin-top:12px"><span class="dot"></span><div><b>AI reviewer:</b> ${h(r.critic)}</div></div>` : ""}
      ${failed.map((g) => `<div class="notice warning"><span class="dot"></span><div>${h(g.gate)}: ${h(g.summary)}</div></div>`).join("")}
      <details style="margin-top:12px"><summary class="small">Show the training code</summary><pre class="code">${h(r.source || "")}</pre></details>
      <label class="field" style="margin-top:14px">What should the agent change? <span class="hint">Needed to refuse. The agent reads it before its next try.</span>
        <textarea id="apNote" rows="2" maxlength="500" placeholder="Don't use the region column; we need a simpler model"></textarea></label>
      <p class="error-text" id="apError" hidden></p>
      <div class="actions" style="margin-top:18px"><button class="btn primary" id="apYes">Approve</button><button class="btn danger" id="apNo">Refuse</button>
        <button class="btn ghost" id="apLater">Decide later</button></div>
      <p class="muted small" style="margin-top:10px">If you refuse, the agent keeps working with your note in mind. Decide later keeps the model waiting; reopen it from the bar on this page. If no one answers in time, it counts as refused.</p></div>`;
    document.body.appendChild(scrim);
    const sheet = scrim.querySelector(".sheet");
    let left = item.seconds_left, closed = false;
    const deadline = Date.now() + left * 1000;
    const countdown = () => { left = Math.max(0, Math.round((deadline - Date.now()) / 1000)); const el = scrim.querySelector("#apLeft"); if (el) el.textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")} left`; if (!left) { close(); on.later(); } };
    const cd = every(1000, countdown); countdown();
    const esc = (e) => { if (e.key === "Escape") later(); };
    document.addEventListener("keydown", esc);
    function close() {
      if (closed) return;
      closed = true;
      clearInterval(cd); timers.delete(cd);
      document.removeEventListener("keydown", esc);
      sheet.classList.add("leaving");
      setTimeout(() => scrim.remove(), matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 280);
    }
    function later() { close(); on.later(); }
    const note = scrim.querySelector("#apNote"), apError = scrim.querySelector("#apError");
    note.addEventListener("input", () => { apError.hidden = true; });
    async function answer(approved, btn) {
      const text = note.value.trim();
      if (!approved && !text) {
        apError.textContent = "Tell the agent what to change, so its next try can fix it.";
        apError.hidden = false; note.focus(); return;
      }
      busy(btn, true, approved ? "Approving…" : "Sending…");
      try {
        await api("/api/approvals", { json: { key, experiment_id: r.experiment_id, approved, note: text } });
        toast(approved ? "Approved. Finishing the run…" : "Refused. The agent will try again with your note.");
        close(); on.answered();
      } catch (e) { busy(btn, false); apError.textContent = e.message; apError.hidden = false; }
    }
    scrim.querySelector("#apYes").addEventListener("click", (e) => answer(true, e.currentTarget));
    scrim.querySelector("#apNo").addEventListener("click", (e) => answer(false, e.currentTarget));
    scrim.querySelector("#apLater").addEventListener("click", later);
    scrim.addEventListener("click", (e) => { if (e.target === scrim) later(); });
    scrim.querySelector("#apYes").focus();
    return { close };
  }

  async function rerun(key, body) {
    try {
      const out = await api(`/api/client/runs/${key}/rerun`, { json: body });
      toast("Started a new run"); location.hash = `#/run/${out.key}`;
    } catch (e) { toast(e.message); }
  }

  /* ---------------------------------------------------------------- results */
  function sentence(r) {
    if (!r.has_model) return r.verdict.reasons[0] || "No model passed every check, so nothing was accepted.";
    const goalMet = r.real !== null && (r.higher_is_better ? r.real >= r.goal : r.real <= r.goal);
    const blocked = Object.values(r.blocked).flat();
    return `${r.model} scores ${fmt(r.real)} ${metricName(r.metric)} on ${r.n_holdout} rows it never saw, ${goalMet ? "meeting" : "short of"} your goal of ${fmt(r.goal, 2)}. ` +
      `It uses ${r.features.length} column${r.features.length === 1 ? "" : "s"}${blocked.length ? `, and ${blocked.length} risky column${blocked.length === 1 ? " was" : "s were"} kept out` : ""}.`;
  }

  async function resultsView(key, token) {
    setNav("models");
    view(`<div class="skeleton"></div><div class="skeleton" style="margin-top:16px;min-height:260px"></div>`);
    let r;
    try { r = await api(`/api/client/runs/${key}/report`); } catch (e) {
      if (e.status === 409) { location.hash = `#/run/${key}`; return; }
      view(`<div class="empty"><h1 class="title">The report isn't available</h1><p class="lede">${h(e.message)}</p><a class="btn" href="#/run/${key}">See the run</a></div>`); return;
    }
    if (token !== routeToken) return;
    const gap = r.promised !== null && r.real !== null ? r.real - r.promised : null;
    const passed = r.checks.filter((c) => c.status === "pass").length;
    const applicable = r.checks.filter((c) => c.status !== "not_applicable").length;
    view(`<div class="hero"><div>
        <p class="eyebrow">Predicts ${h(r.target)} · ${h(r.summary.dataset || "")}</p>
        <h1 class="title">${h(r.verdict.title)}</h1>
        <p class="lede" style="margin-bottom:12px">${h(sentence(r))}</p>
        <div class="actions"><span class="pill ${h(r.verdict.tone)}">${passed} of ${applicable} checks passed</span>${r.has_model ? `<span class="pill neutral">${h(r.model)}</span>` : ""}</div>
      </div></div>
      <div class="tiles" style="margin-top:28px">
        <div class="tile hero"><div class="k">Promised ${h(metricName(r.metric))}</div><div class="v">${fmt(r.promised)}</div><div class="d muted">cross-validation</div></div>
        <div class="tile hero"><div class="k">Real, on hidden rows</div><div class="v">${fmt(r.real)}</div>
          <div class="d ${gap === null ? "muted" : Math.abs(gap) <= 0.02 ? "diff-up" : gap < 0 ? "diff-down" : "diff-up"}">${gap === null ? "not measured" : Math.abs(gap) <= 0.02 ? "holds up" : `${gap > 0 ? "+" : ""}${fmt(gap)} vs promised`}</div></div>
        <div class="tile"><div class="k">Your goal</div><div class="v">${fmt(r.goal, 2)}</div></div>
        <div class="tile"><div class="k">Experiments</div><div class="v">${r.experiments.length}</div></div>
        <div class="tile"><div class="k">Time and cost</div><div class="v">${r.cost.minutes} min</div><div class="d muted">${Math.round((r.cost.tokens || 0) / 1000)}k AI tokens</div></div>
      </div>
      ${r.verdict.reasons.length ? `<div style="margin-top:16px">${r.verdict.reasons.map((x) => `<div class="notice ${r.verdict.tone}"><span class="dot"></span><div>${h(x)}</div></div>`).join("")}</div>` : ""}

      <h2 class="section">Models compared</h2>
      <p class="section-sub">Every model the agent tried, scored with cross-validation. Red bars were rejected by a check, however good they looked.</p>
      <div class="card"><div id="modelsChart"></div>
        <div class="scroll-x" style="margin-top:12px"><table id="expTable"><tr><th>Experiment</th><th>Model</th><th class="right">${h(metricName(r.metric))}</th><th class="right">Columns</th><th>Outcome</th></tr>
        ${r.experiments.map((e, i) => `<tr class="expandable" data-i="${i}"><td>${h(e.id)}</td><td>${h(e.model)}</td><td class="right">${fmt(e.score)}${e.std ? ` <span class="muted small">±${fmt(e.std, 3)}</span>` : ""}</td><td class="right">${e.n_features}</td>
          <td>${e.accepted ? '<span class="pill success">chosen</span>' : e.status === "rejected" ? '<span class="pill danger">rejected</span>' : e.status === "ok" ? '<span class="pill neutral">passed</span>' : '<span class="pill warning">didn\'t finish</span>'}</td></tr>
          <tr class="detail" data-for="${i}" hidden><td colspan="5"><div><b>Why the agent tried it:</b> ${h(e.rationale || "not recorded")}</div>
            ${e.problems.length ? `<div style="margin-top:6px"><b>Checks:</b> ${h(e.problems.join(" · "))}</div>` : ""}
            ${e.error ? `<div style="margin-top:6px"><b>Error:</b> ${h(e.error)}</div>` : ""}
            ${e.critic.length ? `<div style="margin-top:6px"><b>AI reviewer:</b> ${h(e.critic.map((c) => c.decision + (c.concerns.length ? ": " + c.concerns.join("; ") : "")).join(" | "))}</div>` : ""}
            <div style="margin-top:6px"><b>Columns:</b> ${h(e.features.join(", "))}</div></td></tr>`).join("")}</table></div></div>

      <div id="perf"></div>
      <div id="drivers"></div>
      <div id="whatif"></div>
      <div id="scoring"></div>

      <h2 class="section">Trust checks</h2>
      <p class="section-sub">Automatic checks the agent can't switch off. A model is accepted only if none of them fails.</p>
      <div class="grid two"><div class="card">${checklistHtml(r.checks.slice(0, 5))}</div><div class="card">${checklistHtml(r.checks.slice(5))}</div></div>

      <h2 class="section">Kept out of the model</h2>
      <div class="card">${Object.entries(r.blocked).filter(([, v]) => v.length).map(([k, v]) => `<div class="row"><div class="grow"><div class="name">${h(v.join(", "))}</div><div class="muted small">${h(k)}</div></div></div>`).join("") || '<p class="muted" style="margin:0">No columns needed blocking.</p>'}</div>

      <h2 class="section">The story of this run</h2>
      <div class="card">${timelineHtml(r.timeline)}</div>

      <div class="sticky-actions no-print"><div class="actions">
        ${r.has_model ? `<a class="btn primary" href="/api/client/runs/${key}/download">${ICON.download}Download model</a>` : ""}
        <a class="btn" href="/api/client/runs/${key}/report.html" target="_blank" rel="noopener">${ICON.share}Share report</a>
        <button class="btn" id="again">${ICON.redo}Run again</button>
        <a class="btn ghost" href="#/models?compare=${key}">Compare</a>
      </div></div>`);

    if (r.experiments.some((e) => e.score !== null)) {
      C.columns(document.getElementById("modelsChart"), { items: experimentBars(r.experiments, r.goal), goal: r.goal, label: "models compared" });
    }
    document.querySelectorAll("#expTable tr.expandable").forEach((tr) => tr.addEventListener("click", () => {
      const d = document.querySelector(`#expTable tr[data-for="${tr.dataset.i}"]`); d.hidden = !d.hidden;
    }));
    document.getElementById("again").addEventListener("click", (e) => againMenu(e.currentTarget, key));
    if (r.has_model) {
      perfSection(r);
      driversSection(r);
      whatIfSection(key, r);
      scoringSection(key, r);
    }
  }

  function againMenu(anchor, key) {
    const old = document.getElementById("againMenu");
    if (old) { old.remove(); return; }
    const menu = document.createElement("div");
    menu.id = "againMenu"; menu.className = "card";
    menu.style.cssText = "z-index:30;padding:8px;min-width:240px;animation:rise .35s var(--spring)";
    menu.innerHTML = `<div class="list">
      <div class="row link" data-p="">Same settings</div>
      <div class="row link" data-p="fast">Fast and cheap</div>
      <div class="row link" data-p="explainable">Must be explainable</div>
      <div class="row link" data-p="balanced">Best and safest</div>
      </div>`;
    /* The button sits in a sticky bar: pin the menu to the viewport, just above the button. */
    const rect = anchor.getBoundingClientRect();
    menu.style.position = "fixed";
    menu.style.left = `${rect.left}px`;
    menu.style.bottom = `${window.innerHeight - rect.top + 12}px`;
    document.body.appendChild(menu);
    menu.style.left = `${Math.max(12, Math.min(rect.left, window.innerWidth - menu.offsetWidth - 12))}px`;
    menu.querySelectorAll(".row").forEach((row) => row.addEventListener("click", () => { menu.remove(); rerun(key, row.dataset.p ? { preset: row.dataset.p } : {}); }));
    setTimeout(() => document.addEventListener("click", function off(e) { if (!menu.contains(e.target)) { menu.remove(); document.removeEventListener("click", off); } }), 0);
  }

  function perfSection(r) {
    const el = document.getElementById("perf");
    if (r.binary) {
      const b = r.binary;
      const name = namer(r);
      const pos = name(r.classes[1]), neg = name(r.classes[0]);
      el.innerHTML = `<h2 class="section">How well it works</h2>
        <p class="section-sub">Measured on ${r.n_holdout} hidden rows the agent never saw. Move the slider to choose how cautious the model is.</p>
        <div class="card">
          <label class="field">Flag a row as <b>${h(pos)}</b> when the model's score is at least <span class="num" id="tOut"></span>
            <input type="range" id="t" min="0" max="1" step="0.02" value="0.5"></label>
          <div class="slider-out" id="tStats"></div>
          <p id="tWords" style="margin:16px 0 0"></p>
          <div id="hist" style="margin-top:18px"></div>
          <div class="legend"><span><i style="background:var(--violet)"></i>actual ${h(neg)}</span><span><i style="background:var(--blue)"></i>actual ${h(pos)}</span></div>
        </div>
        <div class="grid two" style="margin-top:16px">
          <div class="card"><h3>ROC curve</h3><p class="muted small">Higher and further left is better; the dot is your threshold.</p><div id="roc"></div></div>
          <div class="card"><h3>Who you catch</h3><p class="muted small">If you act on the top-scored share of rows, how many of the ${h(pos)} rows you reach.</p><div id="capture"></div><p class="small" id="captureWords"></p></div>
        </div>`;
      const slider = document.getElementById("t");
      const draw = () => {
        const t = Number(slider.value);
        const row = b.thresholds.reduce((best, x) => Math.abs(x.t - t) < Math.abs(best.t - t) ? x : best, b.thresholds[0]);
        document.getElementById("tOut").textContent = t.toFixed(2);
        const fpr = row.fp + row.tn ? row.fp / (row.fp + row.tn) : 0;
        document.getElementById("tStats").innerHTML = `
          <div class="tile"><div class="k">Rows flagged</div><div class="v">${pct(row.flagged)}</div></div>
          <div class="tile"><div class="k">Right when flagged</div><div class="v">${row.precision === null ? "n/a" : pct(row.precision)}</div></div>
          <div class="tile"><div class="k">${h(pos)} rows caught</div><div class="v">${row.recall === null ? "n/a" : pct(row.recall)}</div></div>
          <div class="tile"><div class="k">Accuracy</div><div class="v">${pct(row.accuracy)}</div></div>`;
        document.getElementById("tWords").innerHTML = `Of <b>${row.tp + row.fn}</b> rows that are ${h(pos)}, the model flags <b>${row.tp}</b> and misses <b>${row.fn}</b>. It also flags <b>${row.fp}</b> of the ${row.fp + row.tn} rows that are ${h(neg)} by mistake.`;
        C.histogram(document.getElementById("hist"), { edges: b.score_hist.edges, marker: t, label: "score distribution",
          series: [{ counts: b.score_hist.negative, color: "var(--violet)", label: `actual ${neg}` }, { counts: b.score_hist.positive, color: "var(--blue)", label: `actual ${pos}` }] });
        C.lines(document.getElementById("roc"), { diagonal: true, xLabel: `false alarms (share of ${neg})`, label: "ROC curve",
          series: [{ points: b.roc, color: "var(--blue)", fill: true }], marker: [fpr, row.recall || 0],
          markerTip: `threshold ${t.toFixed(2)}: ${pct(row.recall)} caught, ${pct(fpr)} false alarms` });
      };
      slider.addEventListener("input", draw);
      draw();
      C.lines(document.getElementById("capture"), { diagonal: true, xLabel: "share of rows you act on", label: "capture curve",
        series: [{ points: [[0, 0]].concat(b.capture.map((c) => [c.share, c.captured])), color: "var(--green)", fill: true }] });
      const c20 = b.capture.find((c) => Math.abs(c.share - 0.2) < 1e-6);
      if (c20) document.getElementById("captureWords").innerHTML = `Acting on the top 20% reaches <b>${pct(c20.captured)}</b> of the ${h(pos)} rows. Picking at random would reach 20%.`;
    } else {
      el.innerHTML = `<h2 class="section">How well it works</h2>
        <p class="section-sub">Measured on ${r.n_holdout} hidden rows the agent never saw. Green cells are right answers.</p>
        <div class="grid two"><div class="card"><h3>Hits and misses</h3><div id="heat"></div></div>
        <div class="card"><h3>By class</h3><div class="scroll-x"><table><tr><th>Class</th><th class="right">Rows</th><th class="right">Right when predicted</th><th class="right">Found</th></tr>
        ${r.per_class.map((c) => `<tr><td>${h(c.label)}</td><td class="right">${c.support}</td><td class="right">${c.precision === null ? "n/a" : pct(c.precision)}</td><td class="right">${c.recall === null ? "n/a" : pct(c.recall)}</td></tr>`).join("")}</table></div></div></div>`;
      C.heat(document.getElementById("heat"), r.classes, r.confusion);
    }
  }

  function driversSection(r) {
    const el = document.getElementById("drivers");
    const items = (r.importance || []).slice(0, 15);
    el.innerHTML = `<h2 class="section">What drives predictions</h2>
      <p class="section-sub">How much the hidden-row score drops when one column is shuffled. A long bar means the model leans on that column.</p>
      <div class="card"><div id="imp"></div>${items.every((i) => i.drop <= 0) ? '<p class="muted small">No single column matters much on its own.</p>' : ""}</div>`;
    C.hbars(document.getElementById("imp"), { label: "feature importance", items: items.map((i) => ({
      label: i.feature, value: Math.max(i.drop, 0), text: (i.drop >= 0 ? "−" : "+") + fmt(Math.abs(i.drop), 3),
      color: i.drop > 0 ? "var(--blue)" : "var(--fill-2)" })) });
  }

  /* Show a slider value with as many decimals as its step, at most 3. */
  function showNum(v, step) {
    const st = Number(step) || 1;
    const dec = st >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(st) - 1e-9));
    return Number(v).toFixed(dec);
  }

  function whatIfSection(key, r) {
    const el = document.getElementById("whatif");
    el.innerHTML = `<h2 class="section">Try a what-if</h2>
      <p class="section-sub">Change any value and see the prediction update. It runs the real model in the sandbox.</p>
      <div class="card"><div class="grid two" style="align-items:start">
        <div class="whatif" id="wiForm">${r.inputs.map((inp, i) => {
          const id = `wi${i}`;
          if (inp.kind === "category") return `<label class="field">${h(inp.name)}<select id="${id}" data-n="${h(inp.name)}">${inp.options.map((o) => `<option ${o === inp.default ? "selected" : ""}>${h(o)}</option>`).join("")}</select></label>`;
          if (inp.kind === "boolean") return `<label class="switch"><input type="checkbox" id="${id}" data-n="${h(inp.name)}" data-b="1" ${inp.default ? "checked" : ""}><div><b>${h(inp.name)}</b></div></label>`;
          return `<label class="field">${h(inp.name)} <span class="hint num" id="${id}o">${showNum(inp.default, inp.step)}</span>
            <input type="range" id="${id}" data-n="${h(inp.name)}" min="${inp.min}" max="${inp.max}" step="${inp.step}" value="${inp.default}"></label>`;
        }).join("")}</div>
        <div><div class="prob" id="wiOut"><p class="muted">Predicting…</p></div>
          <button class="btn small" id="wiReset" style="margin-top:16px">Reset to a typical row</button></div>
      </div></div>`;
    let inflight = null, seq = 0;
    const read = () => Object.fromEntries([...document.querySelectorAll("#wiForm [data-n]")].map((x) =>
      [x.dataset.n, x.dataset.b ? x.checked : x.type === "range" ? Number(x.value) : x.value]));
    const run = async () => {
      const my = ++seq;
      if (inflight) inflight.abort();
      inflight = new AbortController();
      const out = document.getElementById("wiOut");
      out.style.opacity = ".6";
      try {
        const res = await api(`/api/client/runs/${key}/predict`, { json: { rows: [read()] }, signal: inflight.signal });
        if (my !== seq) return;
        const p = res.predictions[0];
        const name = namer(r);
        const sorted = Object.entries(p.probabilities).sort((a, b) => b[1] - a[1]);
        out.innerHTML = `<div class="small muted">Prediction</div><div class="title" style="font-size:36px;margin:0">${h(name(p.prediction))}</div>
          ${sorted.map(([label, v]) => `<div><div class="actions" style="justify-content:space-between"><span>${h(name(label))}</span><span class="num">${pct(v, 1)}</span></div><div class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></div></div>`).join("")}`;
        out.style.opacity = "1";
      } catch (e) { if (e.name !== "AbortError" && my === seq) { out.innerHTML = `<p class="error-text">${h(e.message)}</p>`; out.style.opacity = "1"; } }
    };
    document.querySelectorAll("#wiForm [data-n]").forEach((x) => {
      x.addEventListener("input", () => { const o = document.getElementById(`${x.id}o`); if (o) o.textContent = showNum(x.value, x.step); });
      x.addEventListener("change", run);
    });
    document.getElementById("wiReset").addEventListener("click", () => {
      r.inputs.forEach((inp, i) => { const x = document.getElementById(`wi${i}`); if (inp.kind === "boolean") x.checked = !!inp.default; else x.value = inp.default; const o = document.getElementById(`wi${i}o`); if (o) o.textContent = showNum(inp.default, inp.step); });
      run();
    });
    run();
  }

  function scoringSection(key, r) {
    const el = document.getElementById("scoring");
    el.innerHTML = `<h2 class="section">Score new data</h2>
      <p class="section-sub">Drop a CSV with the same columns (${h(r.features.slice(0, 6).join(", "))}${r.features.length > 6 ? ", …" : ""}). You get it back with a prediction for every row.</p>
      <div class="drop" id="scoreDrop" tabindex="0" role="button" aria-label="Upload rows to score"><div class="icon">${ICON.upload}</div><b>Drop rows to score</b><span class="muted">CSV, up to 100,000 rows</span></div>
      <p class="error-text" id="scoreError" hidden></p>`;
    dropZone(document.getElementById("scoreDrop"), async (file) => {
      const zone = document.getElementById("scoreDrop"), err = document.getElementById("scoreError");
      err.hidden = true; zone.querySelector("b").textContent = `Scoring ${file.name}…`;
      const body = new FormData(); body.append("file", file);
      try {
        const res = await api(`/api/client/runs/${key}/score`, { method: "POST", body, raw: true });
        const blob = await res.blob();
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = (res.headers.get("Content-Disposition") || "").split('filename="')[1]?.replace('"', "") || "predictions.csv";
        a.click(); URL.revokeObjectURL(a.href);
        zone.querySelector("b").textContent = "Done. Drop another file to score more";
        toast("Predictions downloaded");
      } catch (e) { err.textContent = e.message; err.hidden = false; zone.querySelector("b").textContent = "Drop rows to score"; }
    });
  }

  /* ---------------------------------------------------------------- your models + compare */
  async function modelsView(query) {
    setNav("models");
    const preselect = new URLSearchParams(query).get("compare");
    view(`<p class="eyebrow">History</p><h1 class="title">Your models</h1>
      <p class="lede">Every model you've built here. Pick two to compare them side by side.</p>
      <div class="card"><div class="list" id="runList"><div class="skeleton"></div></div></div>
      <div class="sticky-actions" id="cmpBar" hidden><div class="actions"><span class="small" id="cmpText" style="padding:0 10px"></span><button class="btn primary" id="cmpGo">Compare</button></div></div>`);
    let runs = [];
    try { runs = await api("/api/client/runs"); } catch (e) { document.getElementById("runList").innerHTML = `<p class="error-text">${h(e.message)}</p>`; return; }
    if (!runs.length) {
      document.getElementById("runList").innerHTML = `<div class="empty"><h2 class="title">Build your first model</h2><p class="lede" style="margin:0 auto 20px">Upload a CSV and describe what to predict.</p><a class="btn primary" href="#/">New model</a></div>`;
      return;
    }
    const picked = new Set(preselect ? [preselect] : []);
    document.getElementById("runList").innerHTML = runs.map((r) => {
      const [label, tone] = r.state === "finished" ? [r.verdict_title || "Finished", r.tone || "neutral"] : (STATE[r.state] || [r.state, "neutral"]);
      return `<div class="row"><input type="checkbox" aria-label="Pick for comparison" data-k="${r.key}" ${picked.has(r.key) ? "checked" : ""} ${r.state === "finished" ? "" : "disabled"}>
        <div class="grow" style="cursor:pointer" data-open="${r.key}" data-done="${r.state === "finished"}"><div class="name">${h(r.title)}</div>
        <div class="muted small">${h(r.dataset || "")} · ${r.started ? new Date(r.started * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : ""}${r.model ? ` · ${h(r.model)}` : ""}</div></div>
        <div class="num" style="text-align:right;min-width:90px">${r.real !== null && r.real !== undefined ? `<b>${fmt(r.real)}</b><div class="muted small">goal ${fmt(r.goal, 2)}</div>` : ""}</div>
        <span class="pill ${tone} ${r.state === "running" ? "live" : ""}">${h(label)}</span></div>`;
    }).join("");
    document.querySelectorAll("[data-open]").forEach((el) => el.addEventListener("click", () => {
      location.hash = el.dataset.done === "true" ? `#/run/${el.dataset.open}/results` : `#/run/${el.dataset.open}`;
    }));
    const bar = document.getElementById("cmpBar");
    const sync = () => { bar.hidden = picked.size === 0; document.getElementById("cmpText").textContent = picked.size === 2 ? "2 models picked" : "Pick one more"; document.getElementById("cmpGo").disabled = picked.size !== 2; };
    document.querySelectorAll("[data-k]").forEach((cb) => cb.addEventListener("change", () => {
      if (cb.checked) { if (picked.size >= 2) { cb.checked = false; toast("Pick two at most"); return; } picked.add(cb.dataset.k); } else picked.delete(cb.dataset.k);
      sync();
    }));
    document.getElementById("cmpGo").addEventListener("click", () => { const [a, b] = [...picked]; location.hash = `#/compare/${a}/${b}`; });
    sync();
  }

  async function compareView(a, b, token) {
    setNav("models");
    view(`<div class="skeleton"></div>`);
    let ra, rb;
    try { [ra, rb] = await Promise.all([api(`/api/client/runs/${a}/report`), api(`/api/client/runs/${b}/report`)]); } catch (e) {
      view(`<div class="empty"><h1 class="title">Can't compare these</h1><p class="lede">${h(e.message)}</p><a class="btn" href="#/models">Your models</a></div>`); return;
    }
    if (token !== routeToken) return;
    const diff = (x, y) => {
      if (x === null || y === null || x === undefined || y === undefined) return "";
      const d = y - x; return `<span class="${d >= 0 ? "diff-up" : "diff-down"}">${d >= 0 ? "+" : ""}${fmt(d)}</span>`;
    };
    const col = (r, other, key) => {
      const passed = r.checks.filter((c) => c.status === "pass").length;
      const settings = r.contract || {};
      return `<div class="card">
        <p class="eyebrow">${h(r.summary.title)}</p><h2 class="section" style="margin-top:0">${h(r.verdict.title)}</h2>
        <div class="actions"><span class="pill ${h(r.verdict.tone)}">${passed} checks passed</span><span class="pill neutral">${h(r.model)}</span></div>
        <div class="tiles" style="margin-top:16px"><div class="tile"><div class="k">Real ${h(metricName(r.metric))}</div><div class="v">${fmt(r.real)}</div><div class="d">${other ? diff(other.real, r.real) : ""}</div></div>
          <div class="tile"><div class="k">Promised</div><div class="v">${fmt(r.promised)}</div></div>
          <div class="tile"><div class="k">Columns used</div><div class="v">${r.features.length}</div></div>
          <div class="tile"><div class="k">Time</div><div class="v">${r.cost.minutes} min</div></div></div>
        <h3 style="margin-top:20px">Settings</h3>
        <table><tr><td class="muted">Preset</td><td>${h(r.summary.preset || "custom")}</td></tr>
          <tr><td class="muted">Metric and goal</td><td>${h(metricName(r.metric))} ≥ ${fmt(r.goal, 2)}</td></tr>
          <tr><td class="muted">Blocked</td><td>${h(Object.values(r.blocked).flat().join(", ") || "none")}</td></tr>
          <tr><td class="muted">Explainable only</td><td>${settings.interpretable_only ? "yes" : "no"}</td></tr></table>
        <h3 style="margin-top:20px">Top drivers</h3><div id="imp-${key}"></div>
        <a class="btn small" style="margin-top:16px" href="#/run/${key}/results">Open results</a></div>`;
    };
    view(`<p class="eyebrow">Compare</p><h1 class="title">Side by side</h1>
      <p class="lede">Differences in the right column are measured against the left.</p>
      <div class="compare">${col(ra, null, "a")}${col(rb, ra, "b")}</div>`);
    for (const [r, k] of [[ra, "a"], [rb, "b"]]) {
      C.hbars(document.getElementById(`imp-${k}`), { labelWidth: 150, label: "top drivers",
        items: (r.importance || []).slice(0, 6).map((i) => ({ label: i.feature, value: Math.max(i.drop, 0), text: fmt(i.drop, 3) })) });
    }
  }

  /* ---------------------------------------------------------------- router */
  async function route() {
    clearTimers();
    document.querySelectorAll(".scrim, #againMenu").forEach((n) => n.remove());
    const token = ++routeToken;
    const raw = location.hash.replace(/^#/, "") || "/";
    const [path, query] = raw.split("?");
    const parts = path.split("/").filter(Boolean);
    try {
      if (!parts.length) return await newView();
      if (parts[0] === "models") return await modelsView(query || "");
      if (parts[0] === "run" && parts[2] === "results") return await resultsView(parts[1], token);
      if (parts[0] === "run") return await runView(parts[1], token);
      if (parts[0] === "compare") return await compareView(parts[1], parts[2], token);
      location.hash = "#/";
    } catch (e) {
      view(`<div class="empty"><h1 class="title">Something went wrong</h1><p class="lede">${h(e.message)}</p><a class="btn" href="#/">Start over</a></div>`);
    }
  }
  window.addEventListener("hashchange", route);
  route();
})();
