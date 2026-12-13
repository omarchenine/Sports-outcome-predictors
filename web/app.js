/* ──────────────────────────────────────────────────────────────────────────
   Sports Outcome Predictors — front-end
   Renders only from the artefact JSON published by the training pipeline.
   No number on this page is hard-coded.
   ────────────────────────────────────────────────────────────────────────── */
"use strict";

const SPORTS = ["boxing", "mma", "f1", "worldcup"];
const MODEL_LABELS = { elo: "Elo baseline", logistic: "Logistic regression", hist_gbm: "Gradient boosting" };
const ELO_COLOR = "#4c86ff";
const MODEL_COLOR = "#ff6a2b";

const SPORT_META = {
  boxing: {
    icon: "M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6l7-3z",
    source: "octonion/boxing",
    horizon: "1935 – 2015",
    limitation:
      "Bouts are historical and the raw export stops in 2015, so there are no genuinely upcoming fights to score. The model is therefore evaluated retrospectively, and it never sees post-2015 boxing.",
  },
  mma: {
    icon: "M4 6h16M4 12h16M4 18h16",
    source: "Greco1899/scrape_ufc_stats",
    horizon: "1993 – present",
    limitation:
      "MMA bouts involve high variance, finishes, and diverse stylistic matchups. Pre-fight features capture career win rates, striking volume, accuracy, and physical differentials without leakage.",
  },
  f1: {
    icon: "M5 17h14M6 17l1.5-5h9L18 17M9 12V9h6v3",
    source: "Jolpica (Ergast-compatible) API",
    horizon: "1958 – present",
    limitation:
      "Races are reduced to head-to-head pairs among classified finishers. Retirement and mechanical failure are treated as losses to the other car, which is defensible for a pairwise ranking but not the same as predicting a winner outright.",
  },
  worldcup: {
    icon: "M12 3a9 9 0 100 18 9 9 0 000-18zM12 3l3 3-1 4h-4l-1-4 3-3z",
    source: "martj42/international_results",
    horizon: "1872 – present",
    limitation:
      "The World Cup finals sample is small — a handful of tournaments and roughly a hundred decisive matches. Confidence intervals are correspondingly wide, and a single tournament can move the headline metric.",
  },
};

const state = { summary: null, sports: {}, manifest: null, activePredict: "boxing", activeEval: "boxing" };

/* ── Utilities ───────────────────────────────────────────────────────── */
const $ = (id) => document.getElementById(id);
const pct = (x) => (x * 100).toFixed(1) + "%";
const num = (x, d = 3) => Number(x).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function fetchJson(path) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

function svg(width, height, body) {
  return `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="xMidYMid meet" role="img">${body}</svg>`;
}

function label(key) { return MODEL_LABELS[key] || key; }

/* ── Boot ────────────────────────────────────────────────────────────── */
async function boot() {
  try {
    const [summary, boxing, mma, f1, worldcup] = await Promise.all([
      fetchJson("data/summary.json"),
      fetchJson("data/boxing.json"),
      fetchJson("data/mma.json"),
      fetchJson("data/f1.json"),
      fetchJson("data/worldcup.json"),
    ]);
    state.summary = summary;
    state.sports = { boxing, mma, f1, worldcup };
    state.manifest = await fetchJson("data/manifest.json").catch(() => null);

    // Deep-linkable view state: ?sport=f1&eval=worldcup#predict
    const params = new URLSearchParams(window.location.search);
    const sportParam = params.get("sport");
    const evalParam = params.get("eval");
    if (sportParam && state.sports[sportParam]) state.activePredict = sportParam;
    if (evalParam && state.sports[evalParam]) state.activeEval = evalParam;

    renderHero();
    renderSportCards();
    renderPredictorTabs();
    renderPredictor();
    renderEvalTabs();
    renderEvaluation();
    renderTimeline();
    renderSources();
    revealOnScroll();
    const version = $("snapshot-version");
    if (version) version.textContent = summary.snapshot || "—";
  } catch (error) {
    document.querySelector("main").insertAdjacentHTML(
      "afterbegin",
      `<div class="wrap section"><div class="caveat">The published artefacts could not be loaded (${esc(error.message)}). Run <code>python -m sports_predictors.cli train</code> to regenerate <code>web/data</code>.</div></div>`
    );
  }
}

/* ── Hero ────────────────────────────────────────────────────────────── */
function renderHero() {
  const rows = SPORTS.reduce((sum, s) => sum + state.sports[s].counts.modelling_rows, 0);
  const beat = SPORTS.filter((s) => state.summary.sports[s].best_model !== "elo").length;
  const events = SPORTS.reduce((sum, s) => sum + state.sports[s].counts.test_events, 0);
  const cards = [
    { value: rows.toLocaleString(), label: "Modelling rows" },
    { value: events.toLocaleString(), label: "Held-out events" },
    { value: beat + " / 4", label: "Sports where ML beats Elo" },
    { value: state.summary.snapshot || "—", label: "Data snapshot" },
  ];
  $("hero-stats").innerHTML = cards
    .map((c) => `<div class="stat reveal"><div class="stat-value">${esc(c.value)}</div><div class="stat-label">${esc(c.label)}</div></div>`)
    .join("");
  document.querySelectorAll("[data-elo]").forEach((el) => {
    const key = el.dataset.elo;
    const value = state.sports.boxing.elo[key];
    if (value !== undefined) el.textContent = value;
  });
}

/* ── Sport cards ─────────────────────────────────────────────────────── */
function renderSportCards() {
  $("sport-cards").innerHTML = SPORTS.map((sport) => {
    const data = state.sports[sport];
    const summary = state.summary.sports[sport];
    const best = summary.models[summary.best_model];
    const elo = summary.models.elo;
    const delta = elo.log_loss - best.log_loss;
    const meta = SPORT_META[sport];
    return `
      <article class="card sport-card reveal" data-goto="${sport}" tabindex="0" role="button" aria-label="Explore ${esc(data.label)}">
        <svg class="sport-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${meta.icon}" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>
        <h3>${esc(data.label)}</h3>
        <p>${esc(data.blurb)}</p>
        <div class="tag-row">${data.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
        <div class="mini-metrics">
          <div class="mini"><div class="v ${summary.best_model !== "elo" ? "win" : ""}">${pct(best.accuracy)}</div><div class="l">${esc(label(summary.best_model))}</div></div>
          <div class="mini"><div class="v">${pct(elo.accuracy)}</div><div class="l">Elo acc.</div></div>
          <div class="mini"><div class="v">${delta >= 0 ? "-" : "+"}${Math.abs(delta).toFixed(3)}</div><div class="l">Log loss vs Elo</div></div>
        </div>
      </article>`;
  }).join("");

  document.querySelectorAll("[data-goto]").forEach((card) => {
    const go = () => {
      state.activePredict = card.dataset.goto;
      renderPredictorTabs();
      renderPredictor();
      document.getElementById("predict").scrollIntoView({ behavior: "smooth", block: "start" });
    };
    card.addEventListener("click", go);
    card.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}

/* ── Predictor ───────────────────────────────────────────────────────── */
function renderPredictorTabs() {
  $("predict-tabs").innerHTML = SPORTS.map(
    (s) => `<button role="tab" data-sport="${s}" aria-selected="${state.activePredict === s}">${esc(state.sports[s].label)}</button>`
  ).join("");
  document.querySelectorAll("#predict-tabs button").forEach((b) =>
    b.addEventListener("click", () => { state.activePredict = b.dataset.sport; renderPredictorTabs(); renderPredictor(); })
  );
}

function currentPredict() { return state.sports[state.activePredict]; }

function renderPredictor() {
  const data = currentPredict();
  const entities = data.interactive.entities;
  const options = (selected) =>
    entities.map((e) => `<option value="${esc(e.id)}" ${e.id === selected ? "selected" : ""}>${esc(e.id)}</option>`).join("");

  const selectA = $("side-a"), selectB = $("side-b");
  const defaultValue = (index) => entities[Math.min(index, entities.length - 1)].id;
  const keepA = entities.some((e) => e.id === selectA.value) ? selectA.value : defaultValue(0);
  const keepB = entities.some((e) => e.id === selectB.value) ? selectB.value : defaultValue(1);
  selectA.innerHTML = options(keepA);
  selectB.innerHTML = options(keepB);

  $("grid-fields").hidden = state.activePredict !== "f1";

  const note = SPORT_META[state.activePredict].limitation;
  $("predict-note").textContent =
    `${data.interactive.model === "logistic" ? "Logistic regression" : data.interactive.model} coefficients from the ${data.snapshot} snapshot. ` +
    `Rating state reflects every event up to ${data.date_range.all_max}. ${note}`;

  const update = () => renderPredictionOutput(data, selectA.value, selectB.value, Number($("grid-a").value), Number($("grid-b").value));
  selectA.onchange = selectB.onchange = update;
  $("grid-a").oninput = $("grid-b").oninput = update;
  update();
}

function expectedScore(ra, rb) { return 1 / (1 + Math.pow(10, -(ra - rb) / 400)); }

function gridValue(v) { const n = Number(v); return !n || n <= 0 ? 21 : n; }

function buildFeatureValues(data, a, b, gridA, gridB) {
  const byId = Object.fromEntries(data.interactive.entities.map((e) => [e.id, e]));
  const ea = byId[a], eb = byId[b];
  const rest = data.interactive.rest_default;
  const values = {
    neutral: 1, home_advantage: 0,
    elo_primary_a: ea.elo, elo_primary_b: eb.elo, elo_primary_diff: ea.elo - eb.elo,
    elo_primary_exp: expectedScore(ea.elo, eb.elo),
    primary_matches_a: ea.matches, primary_matches_b: eb.matches, primary_matches_diff: ea.matches - eb.matches,
    form_a: ea.form, form_b: eb.form, form_diff: ea.form - eb.form,
    rest_a: rest, rest_b: rest, rest_diff: 0,
  };
  if (data.sport === "f1") {
    const constructors = data.interactive.constructors || {};
    const ca = constructors[ea.constructor_id] || { elo: 1500, matches: 0 };
    const cb = constructors[eb.constructor_id] || { elo: 1500, matches: 0 };
    const ga = gridValue(gridA), gb = gridValue(gridB);
    Object.assign(values, {
      elo_constructor_a: ca.elo, elo_constructor_b: cb.elo, elo_constructor_diff: ca.elo - cb.elo,
      elo_constructor_exp: expectedScore(ca.elo, cb.elo),
      constructor_matches_a: ca.matches, constructor_matches_b: cb.matches, constructor_matches_diff: ca.matches - cb.matches,
      x_grid_a: ga, x_grid_b: gb, x_grid_diff: gb - ga,
    });
  }
  return values;
}

function computeProbability(data, values) {
  const inter = data.interactive;
  let z = inter.intercept;
  inter.features.forEach((f, i) => { z += inter.coefficients[i] * (values[f] !== undefined ? values[f] : 0); });
  return 1 / (1 + Math.exp(-z));
}

const READABLE = {
  elo_primary_diff: "Elo difference (A − B)", elo_primary_a: "Elo rating · A", elo_primary_b: "Elo rating · B",
  elo_primary_exp: "Elo win expectation · A", primary_matches_diff: "Experience gap (bouts/races)",
  form_diff: "Recent-form gap", form_a: "Recent form · A", form_b: "Recent form · B",
  rest_diff: "Rest-days gap", rest_a: "Rest · A", rest_b: "Rest · B",
  elo_constructor_diff: "Constructor Elo difference", elo_constructor_a: "Constructor Elo · A",
  elo_constructor_b: "Constructor Elo · B", elo_constructor_exp: "Constructor expectation · A",
  constructor_matches_diff: "Constructor experience gap", x_grid_diff: "Grid-slot difference (B − A)",
  x_grid_a: "Grid slot · A", x_grid_b: "Grid slot · B", neutral: "Neutral venue", home_advantage: "Home advantage",
};

function renderPredictionOutput(data, a, b, gridA, gridB) {
  const out = $("predict-output");
  if (a === b) {
    out.innerHTML = `<p class="verdict">Pick two different competitors.</p>`;
    $("meta-a").textContent = "";
    $("meta-b").textContent = "";
    return;
  }
  const values = buildFeatureValues(data, a, b, gridA, gridB);
  const pModel = computeProbability(data, values);
  const pElo = values.elo_primary_exp;

  const byId = Object.fromEntries(data.interactive.entities.map((e) => [e.id, e]));
  $("meta-a").textContent = `${byId[a].elo} Elo · ${byId[a].matches} ${data.sport === "f1" ? "starts" : "bouts/matches"} · ${byId[a].last_date}`;
  $("meta-b").textContent = `${byId[b].elo} Elo · ${byId[b].matches} ${data.sport === "f1" ? "starts" : "bouts/matches"} · ${byId[b].last_date}`;

  const contributions = data.interactive.features
    .map((f, i) => ({ feature: f, contribution: data.interactive.coefficients[i] * (values[f] || 0) }))
    .filter((c) => Math.abs(c.contribution) > 1e-6)
    .sort((x, y) => Math.abs(y.contribution) - Math.abs(x.contribution))
    .slice(0, 7);

  const winner = pModel >= 0.5 ? a : b;
  const agree = Math.abs(pModel - pElo) < 0.02;

  out.innerHTML = `
    <div class="prob-row"><span class="prob-name">${esc(winner)}</span><span class="prob-value">${pct(Math.max(pModel, 1 - pModel))}</span></div>
    <div class="compare-line"><span>Elo</span><div class="bar bar-elo"><span style="width:${(pElo * 100).toFixed(1)}%"></span></div><span class="cv">${pct(pElo)}</span></div>
    <div class="compare-line"><span>Model</span><div class="bar bar-model"><span style="width:${(pModel * 100).toFixed(1)}%"></span></div><span class="cv">${pct(pModel)}</span></div>
    <div class="verdict">
      Elo favours <b>${esc(pElo >= 0.5 ? a : b)}</b>; the model favours <b>${esc(winner)}</b>.
      ${agree ? "The two agree." : `<span class="disagree">They disagree by ${(Math.abs(pModel - pElo) * 100).toFixed(1)} points of probability.</span>`}
    </div>
    <table class="feature-table">
      <caption>Contribution to the model log-odds</caption>
      <tbody>${contributions.map((c) => `<tr><td>${esc(READABLE[c.feature] || c.feature)}</td><td>${c.contribution >= 0 ? "+" : ""}${c.contribution.toFixed(3)}</td></tr>`).join("")}</tbody>
    </table>
    <div class="legend"><span><i class="swatch elo"></i>Elo baseline</span><span><i class="swatch model"></i>Fitted model</span></div>`;
}

/* ── Evaluation dashboard ────────────────────────────────────────────── */
function renderEvalTabs() {
  $("eval-tabs").innerHTML = SPORTS.map(
    (s) => `<button role="tab" data-sport="${s}" aria-selected="${state.activeEval === s}">${esc(state.sports[s].label)}</button>`
  ).join("");
  document.querySelectorAll("#eval-tabs button").forEach((b) =>
    b.addEventListener("click", () => { state.activeEval = b.dataset.sport; renderEvalTabs(); renderEvaluation(); })
  );
}

function metricCard(labelText, value, sub, best) {
  return `<div class="metric-card ${best ? "best" : ""}"><div class="m-label">${labelText}</div><div class="m-value">${value}</div><div class="m-sub">${sub}</div></div>`;
}

function renderEvaluation() {
  const data = state.sports[state.activeEval];
  const bestKey = data.best_model;
  const best = data.models[bestKey];
  const elo = data.models.elo;
  const ci = (b) => `${b.low.toFixed(3)}–${b.high.toFixed(3)}`;

  const cards = [
    metricCard("Accuracy · best model", pct(best.accuracy), `${ci(best.ci.accuracy)} 95% CI`, true),
    metricCard("Log loss", num(best.log_loss, 3), `Elo ${num(elo.log_loss, 3)}`, best.log_loss < elo.log_loss),
    metricCard("Brier score", num(best.brier, 3), `Elo ${num(elo.brier, 3)}`, best.brier < elo.brier),
    metricCard("Calibration (ECE)", num(best.ece, 3), "lower is better", best.ece < elo.ece),
    metricCard("Test matches", best.n.toLocaleString(), `${data.counts.test_events.toLocaleString()} events`),
    metricCard("Base rate", pct(best.base_rate), "side-A win share"),
  ];

  const rows = Object.entries(data.models).map(([key, m]) => `
    <tr class="${key === bestKey ? "is-best" : ""}">
      <td>${esc(label(key))}${key === bestKey ? " ★" : ""}</td>
      <td class="num">${pct(m.accuracy)}</td>
      <td class="num">${m.accuracy !== null ? ci(m.ci.accuracy) : ""}</td>
      <td class="num">${num(m.log_loss, 3)}</td>
      <td class="num">${num(m.brier, 3)}</td>
      <td class="num">${num(m.ece, 3)}</td>
    </tr>`).join("");

  $("eval-panel").innerHTML = `
    <div class="metric-cards">${cards.join("")}</div>
    <div class="chart-grid">
      <div class="chart-card">
        <div class="chart-head"><h3>Model vs. Elo baseline</h3><p>Normalised per metric</p></div>
        ${comparisonChart(data)}
        <div class="legend"><span><i class="swatch elo"></i>Elo</span><span><i class="swatch model"></i>${esc(label(bestKey))}</span></div>
      </div>
      <div class="chart-card">
        <div class="chart-head"><h3>Calibration</h3><p>predicted vs. observed frequency</p></div>
        ${calibrationChart(best, elo)}
        <div class="legend"><span><i class="swatch model"></i>${esc(label(bestKey))}</span><span><i class="swatch elo"></i>Elo</span><span>— — perfect</span></div>
      </div>
    </div>
    <div class="chart-card">
      <div class="chart-head"><h3>Headline metrics by model</h3><p>Held-out matches only</p></div>
      <div class="table-wrap">
        <table class="data">
          <thead><tr><th>Model</th><th>Accuracy</th><th>Accuracy 95% CI</th><th>Log loss</th><th>Brier</th><th>ECE</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>
    <div class="chart-grid">
      <div class="chart-card">
        <div class="chart-head"><h3>Log loss by year</h3><p>Chronological drift</p></div>
        ${yearlyChart(data)}
        <div class="legend"><span><i class="swatch elo"></i>Elo</span><span><i class="swatch model"></i>${esc(label(bestKey))}</span></div>
      </div>
      <div class="chart-card">
        <div class="chart-head"><h3>Predicted-probability distribution</h3><p>${data.examples.length} most prominent held-out events</p></div>
        ${distributionChart(data)}
      </div>
    </div>
    <div class="chart-grid">
      <div class="chart-card">
        <div class="chart-head"><h3>Confusion matrix · ${esc(label(bestKey))}</h3><p>threshold 0.50</p></div>
        ${confusionChart(best.confusion)}
      </div>
      <div class="chart-card">
        <div class="chart-head"><h3>Top ratings · Elo snapshot</h3><p>Final pre-test rating state</p></div>
        ${eloChart(data.interactive.entities)}
      </div>
    </div>
    <div class="caveat"><b>Limitation.</b> ${esc(SPORT_META[state.activeEval].limitation)}</div>`;

  $("eval-disclaimer").textContent =
    `Evaluation window: ${data.date_range.test_min} → ${data.date_range.test_max}. ` +
    `Training data ends at the ${data.cutoff} cutoff. Base rate ${pct(best.base_rate)} means a coin-flip baseline scores ${pct(Math.max(best.base_rate, 1 - best.base_rate))} accuracy.`;
}

/* ── Charts ──────────────────────────────────────────────────────────── */
function comparisonChart(data) {
  const metrics = [
    { key: "accuracy", name: "Accuracy", invert: false },
    { key: "log_loss", name: "Log loss", invert: true },
  ];
  const models = ["elo", data.best_model].filter((v, i, self) => self.indexOf(v) === i);
  const w = 480, rowH = 54, h = metrics.length * rowH + 20;
  let body = "";
  metrics.forEach((metric, mi) => {
    const values = models.map((m) => data.models[m][metric.key]);
    const max = Math.max(...values) * 1.05;
    const y = 18 + mi * rowH;
    body += `<text x="0" y="${y}" fill="#9b9ba6" font-size="11">${metric.name}</text>`;
    models.forEach((m, i) => {
      const value = data.models[m][metric.key];
      const barW = Math.max(2, (value / max) * (w - 120));
      const by = y + 8 + i * 15;
      const color = m === "elo" ? ELO_COLOR : MODEL_COLOR;
      body += `<rect x="96" y="${by}" width="${barW}" height="11" rx="5.5" fill="${color}" opacity="0.9"></rect>`;
      body += `<text x="${96 + barW + 8}" y="${by + 10}" fill="#f5f5f7" font-size="11" font-family="monospace">${value.toFixed(3)}</text>`;
    });
  });
  return `<div class="chart">${svg(w, h, body)}</div>`;
}

function calibrationChart(best, elo) {
  const w = 300, h = 300, pad = 40;
  const sx = (v) => pad + v * (w - pad * 1.4);
  const sy = (v) => h - pad - v * (h - pad * 1.4);
  let body = `<rect x="${pad}" y="${pad * 0.4}" width="${w - pad * 1.4}" height="${h - pad * 1.4}" fill="#0e0e11" stroke="#232329"></rect>`;
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
    body += `<line x1="${sx(t)}" y1="${sy(0)}" x2="${sx(t)}" y2="${sy(1)}" stroke="#1b1b21"></line>`;
    body += `<line x1="${sx(0)}" y1="${sy(t)}" x2="${sx(1)}" y2="${sy(t)}" stroke="#1b1b21"></line>`;
    body += `<text x="${sx(t)}" y="${h - pad + 16}" fill="#6d6d78" font-size="9" text-anchor="middle">${t.toFixed(2)}</text>`;
    body += `<text x="${pad - 8}" y="${sy(t) + 3}" fill="#6d6d78" font-size="9" text-anchor="end">${t.toFixed(2)}</text>`;
  });
  body += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#3a3a44" stroke-dasharray="4 4"></line>`;
  const series = [
    { block: elo, color: ELO_COLOR },
    { block: best, color: MODEL_COLOR },
  ];
  series.forEach(({ block, color }) => {
    const pts = block.calibration.map((b) => `${sx(b.mean_predicted)},${sy(b.fraction_positive)}`).join(" ");
    body += `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"></polyline>`;
    block.calibration.forEach((b) => {
      const r = 3 + Math.min(5, Math.sqrt(b.count) / 6);
      body += `<circle cx="${sx(b.mean_predicted)}" cy="${sy(b.fraction_positive)}" r="${r.toFixed(1)}" fill="${color}"></circle>`;
    });
  });
  body += `<text x="${(w + pad) / 2}" y="${h - 6}" fill="#9b9ba6" font-size="10" text-anchor="middle">mean predicted probability</text>`;
  return `<div class="chart">${svg(w, h, body)}</div>`;
}

function yearlyChart(data) {
  const rows = data.yearly;
  if (!rows.length) return `<p class="muted">No yearly breakdown available.</p>`;
  const w = 480, h = 240, pad = 38;
  const xs = (i) => pad + (rows.length === 1 ? 0.5 : i / (rows.length - 1)) * (w - pad * 1.4);
  const maxLoss = Math.max(...rows.map((r) => Math.max(r.logloss_elo, r.logloss_best))) * 1.08;
  const ys = (v) => h - pad - (v / maxLoss) * (h - pad * 1.5);
  let body = `<line x1="${pad}" y1="${h - pad}" x2="${w - pad * 0.4}" y2="${h - pad}" stroke="#232329"></line>`;
  body += `<line x1="${pad}" y1="${pad * 0.5}" x2="${pad}" y2="${h - pad}" stroke="#232329"></line>`;
  body += `<text x="${pad - 6}" y="${ys(maxLoss) + 10}" fill="#6d6d78" font-size="9" text-anchor="end">${maxLoss.toFixed(2)}</text>`;
  body += `<text x="${pad - 6}" y="${h - pad + 3}" fill="#6d6d78" font-size="9" text-anchor="end">0</text>`;
  const line = (key, color) => {
    const pts = rows.map((r, i) => `${xs(i)},${ys(r[key])}`).join(" ");
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2"></polyline>` +
      rows.map((r, i) => `<circle cx="${xs(i)}" cy="${ys(r[key])}" r="2.6" fill="${color}"></circle>`).join("");
  };
  body += line("logloss_elo", ELO_COLOR);
  body += line("logloss_best", MODEL_COLOR);
  const step = Math.ceil(rows.length / 8);
  rows.forEach((r, i) => {
    if (i % step === 0 || i === rows.length - 1)
      body += `<text x="${xs(i)}" y="${h - pad + 15}" fill="#6d6d78" font-size="9" text-anchor="middle">${r.year}</text>`;
  });
  return `<div class="chart">${svg(w, h, body)}</div>`;
}

function distributionChart(data) {
  const probs = data.examples.map((e) => e.p_best);
  const bins = new Array(10).fill(0);
  probs.forEach((p) => { bins[Math.min(9, Math.floor(p * 10))] += 1; });
  const w = 460, h = 200, pad = 34;
  const max = Math.max(...bins);
  const bw = (w - pad * 1.4) / 10;
  let body = "";
  bins.forEach((count, i) => {
    const bh = max ? (count / max) * (h - pad * 1.5) : 0;
    const x = pad + i * bw;
    body += `<rect x="${x + 2}" y="${h - pad - bh}" width="${bw - 4}" height="${bh}" rx="3" fill="${MODEL_COLOR}" opacity="0.82"></rect>`;
    if (count) body += `<text x="${x + bw / 2}" y="${h - pad - bh - 4}" fill="#9b9ba6" font-size="9" text-anchor="middle">${count}</text>`;
  });
  body += `<line x1="${pad + bw * 5}" y1="${pad * 0.4}" x2="${pad + bw * 5}" y2="${h - pad}" stroke="#3a3a44" stroke-dasharray="4 4"></line>`;
  body += `<text x="${pad + bw * 5 + 4}" y="${pad * 0.7}" fill="#6d6d78" font-size="9">0.50</text>`;
  body += `<text x="${w / 2}" y="${h - 8}" fill="#9b9ba6" font-size="10" text-anchor="middle">model probability that side A wins</text>`;
  return `<div class="chart">${svg(w, h, body)}</div>`;
}

function confusionChart(c) {
  const cells = [
    { label: "True positive", value: c.true_positive, x: 1, y: 0 },
    { label: "False positive", value: c.false_positive, x: 0, y: 0 },
    { label: "False negative", value: c.false_negative, x: 1, y: 1 },
    { label: "True negative", value: c.true_negative, x: 0, y: 1 },
  ];
  const size = 108, gap = 8, pad = 44;
  const total = c.true_positive + c.false_positive + c.false_negative + c.true_negative || 1;
  let body = "";
  cells.forEach((cell) => {
    const x = pad + cell.x * (size + gap), y = pad + cell.y * (size + gap);
    const share = cell.value / total;
    body += `<rect x="${x}" y="${y}" width="${size}" height="${size}" rx="10" fill="${MODEL_COLOR}" opacity="${(0.12 + share * 0.8).toFixed(2)}"></rect>`;
    body += `<text x="${x + size / 2}" y="${y + size / 2 + 4}" fill="#f5f5f7" font-size="17" font-family="monospace" text-anchor="middle">${cell.value}</text>`;
    body += `<text x="${x + size / 2}" y="${y + size - 8}" fill="#0b0b0d" font-size="8.5" text-anchor="middle">${cell.label}</text>`;
  });
  body += `<text x="${pad + size + gap + size / 2}" y="${pad - 16}" fill="#9b9ba6" font-size="10" text-anchor="middle">predicted A wins</text>`;
  body += `<text x="${pad - 10}" y="${pad + (size + gap) + size / 2}" fill="#9b9ba6" font-size="10" text-anchor="end" transform="rotate(-90 ${pad - 10} ${pad + (size + gap) + size / 2})">actual</text>`;
  body += `<text x="${pad + size / 2}" y="${pad + size + gap + size + 20}" fill="#6d6d78" font-size="9" text-anchor="middle">A wins</text>`;
  body += `<text x="${pad + size + gap + size / 2}" y="${pad + size + gap + size + 20}" fill="#6d6d78" font-size="9" text-anchor="middle">B wins</text>`;
  return `<div class="chart">${svg(pad + (size + gap) * 2, pad + (size + gap) * 2 + 24, body)}</div>`;
}

function eloChart(entities) {
  const top = [...entities].sort((a, b) => b.elo - a.elo).slice(0, 9);
  if (!top.length) return `<p class="muted">No entities.</p>`;
  const w = 460, rowH = 26, h = top.length * rowH + 16;
  const min = Math.min(...top.map((t) => t.elo)), max = Math.max(...top.map((t) => t.elo));
  const span = Math.max(1, max - min);
  const sx = (v) => 150 + ((v - min) / span) * (w - 210);
  let body = "";
  top.forEach((t, i) => {
    const y = 12 + i * rowH;
    body += `<text x="0" y="${y + 11}" fill="#c9c9d1" font-size="10.5">${esc(t.id.length > 22 ? t.id.slice(0, 21) + "…" : t.id)}</text>`;
    body += `<rect x="150" y="${y + 2}" width="${Math.max(2, sx(t.elo) - 150)}" height="14" rx="7" fill="${MODEL_COLOR}" opacity="${(0.35 + 0.6 * (t.elo - min) / span).toFixed(2)}"></rect>`;
    body += `<text x="${sx(t.elo) + 6}" y="${y + 13}" fill="#f5f5f7" font-size="10" font-family="monospace">${t.elo}</text>`;
  });
  return `<div class="chart">${svg(w, h, body)}</div>`;
}

function renderTimeline() {
  const w = 900, rowH = 74, h = SPORTS.length * rowH + 30, pad = 20;
  const all = SPORTS.flatMap((s) => [state.sports[s].date_range.all_min, state.sports[s].date_range.all_max]).map((d) => new Date(d).getTime());
  const t0 = Math.min(...all), t1 = Math.max(...all);
  const sx = (t) => pad + ((t - t0) / (t1 - t0)) * (w - pad * 2);
  let body = "";
  const years = [];
  for (let y = 1940; y <= 2025; y += 10) years.push(y);
  years.forEach((y) => {
    const x = sx(new Date(`${y}-01-01`).getTime());
    body += `<line x1="${x}" y1="${pad}" x2="${x}" y2="${h - 24}" stroke="#1b1b21"></line>`;
    body += `<text x="${x}" y="${h - 8}" fill="#6d6d78" font-size="10" text-anchor="middle">${y}</text>`;
  });
  SPORTS.forEach((sport, i) => {
    const d = state.sports[sport];
    const y = 18 + i * rowH;
    const start = sx(new Date(d.date_range.all_min).getTime());
    const end = sx(new Date(d.date_range.all_max).getTime());
    const cut = sx(new Date(d.cutoff).getTime());
    const testMin = sx(new Date(d.date_range.test_min).getTime());
    const testMax = sx(new Date(d.date_range.test_max).getTime());
    body += `<text x="${pad}" y="${y - 4}" fill="#c9c9d1" font-size="12">${esc(d.label)}</text>`;
    body += `<rect x="${start}" y="${y}" width="${end - start}" height="20" rx="6" fill="#4c86ff" opacity="0.22"></rect>`;
    body += `<rect x="${testMin}" y="${y}" width="${Math.max(2, testMax - testMin)}" height="20" rx="6" fill="${MODEL_COLOR}" opacity="0.55"></rect>`;
    body += `<line x1="${cut}" y1="${y - 6}" x2="${cut}" y2="${y + 26}" stroke="${MODEL_COLOR}" stroke-width="1.5" stroke-dasharray="3 3"></line>`;
    body += `<text x="${end + 6}" y="${y + 14}" fill="#9b9ba6" font-size="10">${d.counts.train_rows.toLocaleString()} train · ${d.counts.test_rows.toLocaleString()} test</text>`;
  });
  $("timeline-chart").innerHTML = svg(w, h, body);
}

/* ── Data sources ────────────────────────────────────────────────────── */
function renderSources() {
  const rows = SPORTS.map((sport) => {
    const d = state.sports[sport];
    const meta = SPORT_META[sport];
    return `<tr>
      <td><b>${esc(d.label)}</b></td>
      <td>${esc(meta.source)}</td>
      <td>${esc(meta.horizon)}</td>
      <td class="num">${d.counts.modelling_rows.toLocaleString()}</td>
      <td class="num">${d.counts.test_rows.toLocaleString()}</td>
      <td style="text-align:left">${esc(meta.limitation)}</td>
    </tr>`;
  }).join("");
  $("source-table").innerHTML = `<div class="table-wrap"><table class="data">
      <thead><tr><th>Sport</th><th>Source</th><th>Coverage</th><th>Rows</th><th>Test rows</th><th>Limitations</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;

  if (state.manifest) {
    const entries = Object.entries(state.manifest).slice(0, 24);
    $("provenance").innerHTML = `<h3>Provenance manifest</h3><table><tbody>${entries
      .map(([file, info]) => `<tr><td>${esc(file)}</td><td>${esc((info.sha256 || "").slice(0, 16))}…</td><td>${esc(String(info.fetched_at || ""))}</td></tr>`)
      .join("")}</tbody></table>`;
  }
}

/* ── Reveal ──────────────────────────────────────────────────────────── */
function revealOnScroll() {
  const items = document.querySelectorAll(".reveal");
  if (!("IntersectionObserver" in window)) { items.forEach((el) => el.classList.add("in")); return; }
  const observer = new IntersectionObserver(
    (entries) => entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); observer.unobserve(e.target); } }),
    { threshold: 0.12 }
  );
  items.forEach((el) => observer.observe(el));
}

document.addEventListener("DOMContentLoaded", boot);
