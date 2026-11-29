/* Ground Eyes public demo (GE-0054).
 *
 * This file lays out images and tables. It deliberately does no geometry and
 * no plotting: the strip, tadpole, stereonet and rose arrive pre-rendered from
 * `ge_viewer.plots`, and the review order arrives precomputed in `runs.json`.
 *
 * MVP.md section 3's sinusoid equation is only safe in `ge_viewer.plots`
 * because `TestTraceAgreesWithDipnet` checks it against `dipnet`. A JavaScript
 * copy of that formula would have no equivalent guard, so there isn't one
 * (ADR 0004).
 *
 * Likewise, no number on this page is written here. Everything numeric comes
 * out of `data/results.json`, which the exporter reads from `docs/results.md`.
 */

"use strict";

const PLOTS = [
  ["tadpole", "Tadpole plot", "Dip against depth. The dot is the pick; the tail points down-dip."],
  ["stereonet", "Stereonet", "Poles to planes, equal area. A fracture set is a cluster of poles."],
  ["rose", "Rose diagram", "Dip-azimuth histogram, each set normalised to its own maximum."],
];

const state = { runs: [], results: {}, current: null, decisions: new Map() };

/* ---- loading ----------------------------------------------------------- */

async function loadJson(path) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path} answered ${response.status}`);
  return response.json();
}

async function start() {
  try {
    const [manifest, results] = await Promise.all([
      loadJson("data/runs.json"),
      loadJson("data/results.json"),
    ]);
    state.runs = manifest.runs;
    state.results = results;
    document.getElementById("footer-checkpoint").textContent = `checkpoint ${manifest.checkpoint}`;
    renderTabs();
    renderResults();
    renderGap();
    await selectRun(state.runs[0].id);
  } catch (error) {
    showLoadFailure(error);
  }
}

function showLoadFailure(error) {
  // A `file://` open cannot fetch sibling files: the page's origin is opaque,
  // so the browser blocks it. Say so plainly with the fix, rather than
  // leaving empty panels that look like a broken deploy.
  const section = document.getElementById("runs");
  section.innerHTML =
    '<h2>Runs</h2><div class="error"><p><strong>Could not load the run data.</strong></p>' +
    "<p>Opening this file directly from disk will do that: a page on a <code>file://</code> " +
    "origin is not allowed to fetch its sibling files. Serve the folder over HTTP instead:</p>" +
    "<pre class=\"cmd\"><code>cd apps/web &amp;&amp; python3 -m http.server 8080</code></pre>" +
    `<p class="fine">${String(error)}</p></div>`;
}

/* ---- runs -------------------------------------------------------------- */

function renderTabs() {
  const tabs = document.getElementById("run-tabs");
  tabs.replaceChildren();
  for (const run of state.runs) {
    const button = document.createElement("button");
    button.className = "tab";
    button.type = "button";
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", "false");
    button.dataset.run = run.id;
    button.textContent =
      run.domain === "synthetic"
        ? "Synthetic"
        : `${run.md_start_m.toFixed(0)}–${run.md_stop_m.toFixed(0)} m`;
    button.addEventListener("click", () => selectRun(run.id));
    tabs.append(button);
  }
}

async function selectRun(id) {
  const run = state.runs.find((candidate) => candidate.id === id);
  if (!run) return;
  state.current = run;

  for (const tab of document.querySelectorAll(".tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.run === id));
  }

  renderMeta(run);
  renderFigures(run);
  const picks = await loadJson(`data/${run.files.picks}`);
  renderQueue(run, picks.records);
}

function renderMeta(run) {
  const synthetic = run.domain === "synthetic";
  const pills = [
    synthetic ? "generated strip" : `well ${run.well}`,
    `${run.md_start_m.toFixed(1)}–${run.md_stop_m.toFixed(1)} m MD`,
    `${run.predicted_count} predicted`,
    synthetic ? `${run.expert_count} ground truth` : `${run.expert_count} expert`,
    `threshold ${run.threshold}`,
  ];
  const meta = document.getElementById("run-meta");
  meta.replaceChildren();
  for (const text of pills) {
    const pill = document.createElement("div");
    pill.className = "pill";
    pill.textContent = text;
    meta.append(pill);
  }
}

function figure(src, alt, title, caption, className) {
  const element = document.createElement("figure");
  if (className) element.className = className;
  const image = document.createElement("img");
  image.src = src;
  image.alt = alt;
  image.loading = "lazy";
  const figcaption = document.createElement("figcaption");
  const strong = document.createElement("strong");
  strong.textContent = title;
  figcaption.append(strong, document.createTextNode(` — ${caption}`));
  element.append(image, figcaption);
  return element;
}

function renderFigures(run) {
  const host = document.getElementById("run-figures");
  host.replaceChildren();

  host.append(
    figure(
      `data/${run.files.strip}`,
      `Unrolled borehole image over ${run.md_start_m.toFixed(1)} to ${run.md_stop_m.toFixed(1)} metres, with fitted sinusoids drawn over it`,
      "Image strip",
      "Depth down, azimuth across. White columns are pad gaps, where the tool measured nothing. Curves are fitted planes, coloured by confidence.",
      "strip",
    ),
  );

  const plots = document.createElement("div");
  plots.className = "plots";
  const reference = run.domain === "synthetic" ? "the generator's exact planes" : "expert picks";
  for (const [key, title, caption] of PLOTS) {
    const extra = key === "tadpole" ? "" : ` Predictions against ${reference}.`;
    plots.append(
      figure(`data/${run.files[key]}`, `${title} for this run`, title, caption + extra),
    );
  }
  host.append(plots);
}

/* ---- results ----------------------------------------------------------- */

const LABELS = {
  "05-model-real": "DipNet (model)",
  "05-hough-real": "Hough baseline",
  "05-edge-ransac-real": "Edge + RANSAC baseline",
  "07-model-synthetic": "DipNet on synthetic",
  "08-real-threshold": "DipNet, threshold fitted on real rock",
  "13-fitter-gates": "DipNet, fitter gates measured",
};

// Rows that chose something on the blocks they then scored. `docs/results.md`
// says of `08-real-threshold`: "This is an in-sample fit, not a test score" -
// it swept its threshold on the 47 reserved adaptation blocks and scored those
// same blocks, and `13-fitter-gates` reads the same run. They carry the
// highest F1 in the table, over a different depth interval and a different
// pick count from the three test rows, so a table that sets them side by side
// unmarked invites exactly the comparison README.md refuses to make.
//
// An explicit list, like LABELS, rather than a rule inferred from the numbers:
// which runs held out their test blocks is a fact about the experiments, not
// something a page should guess from a column.
const IN_SAMPLE = new Set(["08-real-threshold", "13-fitter-gates"]);

function metric(value, places = 3) {
  return value === null || value === undefined ? null : value.toFixed(places);
}

function cell(row, value, extraClass = "") {
  const td = document.createElement("td");
  if (value === null) {
    td.className = `na ${extraClass}`.trim();
    td.textContent = "n/a";
  } else {
    td.className = `num ${extraClass}`.trim();
    td.textContent = value;
  }
  row.append(td);
  return td;
}

function renderResults() {
  const body = document.querySelector("#results-table tbody");
  body.replaceChildren();

  // Even the tolerance is read rather than written into the prose. It is a
  // measured value (GE-0029), and every row carries the one it was scored at.
  const tolerances = [...new Set(Object.values(state.results).map((row) => row.tolerance_m))];
  document.getElementById("tolerance").textContent =
    tolerances.length === 1 ? `of ±${tolerances[0]} m` : "recorded per row";

  for (const [name, row] of Object.entries(state.results)) {
    const tr = document.createElement("tr");
    const inSample = IN_SAMPLE.has(name);
    if (row.well !== "synthetic") tr.className = "is-real";
    if (inSample) tr.className = `${tr.className} is-in-sample`.trim();

    const label = document.createElement("td");
    label.textContent = LABELS[name] || name;
    if (inSample) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "in-sample";
      tag.title = "Scored on the same blocks it was fitted on, not on the test blocks.";
      label.append(" ", tag);
    }
    tr.append(label);

    const well = document.createElement("td");
    well.textContent = row.well;
    tr.append(well);

    cell(tr, metric(row.precision));
    cell(tr, metric(row.recall));
    cell(tr, metric(row.f1));
    cell(tr, metric(row.orientation_within_10_deg));
    cell(tr, metric(row.type_accuracy));
    cell(tr, metric(row.calibration_error));
    cell(tr, `${row.n_matched} / ${row.n_expert}`);

    body.append(tr);
  }
}

function card(title, value, tone, note) {
  const element = document.createElement("div");
  element.className = "card";
  const heading = document.createElement("h3");
  heading.textContent = title;
  const big = document.createElement("span");
  big.className = `big ${tone}`.trim();
  big.textContent = value;
  const paragraph = document.createElement("p");
  paragraph.textContent = note;
  element.append(heading, big, paragraph);
  return element;
}

function renderGap() {
  const synthetic = state.results["07-model-synthetic"];
  const real = state.results["05-model-real"];
  const host = document.getElementById("gap-cards");
  host.replaceChildren();
  if (!synthetic || !real) return;

  host.append(
    card(
      "Pick F1 — synthetic",
      metric(synthetic.f1) ?? "n/a",
      "good",
      "Held-out generated strips: the data the network was trained on.",
    ),
    card(
      "Pick F1 — real granite",
      metric(real.f1) ?? "n/a",
      "warn",
      `Real 16A test blocks, ${real.n_matched} of ${real.n_expert} published picks matched.`,
    ),
    card(
      "Precision — synthetic",
      metric(synthetic.precision) ?? "n/a",
      "good",
      "Almost every predicted pick on synthetic is a real one.",
    ),
    card(
      "Precision — real granite",
      metric(real.precision) ?? "n/a",
      "warn",
      "On real rock most predictions match no published pick: the mask is far too dense.",
    ),
  );
}

/* ---- review queue ------------------------------------------------------ */

const DECISIONS = ["accept", "edit", "reject"];

function renderQueue(run, records) {
  const body = document.querySelector("#queue-table tbody");
  body.replaceChildren();

  // `queue_md_m` is the order `ge_viewer.app.sorted_for_review` produced at
  // export time - lowest confidence first. Re-sorting here would be a second
  // implementation of the one thing experiment 7 is about.
  const byDepth = new Map(records.map((record) => [record.where.md_m.toFixed(3), record]));

  document.getElementById("queue-count").textContent =
    records.length === 0
      ? "no picks in this run"
      : `${records.length} pick(s), least confident first`;

  for (const depth of run.queue_md_m) {
    const record = byDepth.get(depth.toFixed(3));
    if (!record) continue;
    body.append(queueRow(run, record));
  }
  refreshDownload();
}

function queueRow(run, record) {
  const tr = document.createElement("tr");
  const key = `${run.id}@${record.where.md_m.toFixed(3)}`;

  const depth = document.createElement("td");
  depth.textContent = record.where.md_m.toFixed(2);
  tr.append(depth);

  cell(tr, record.value.dip_deg.toFixed(1));
  cell(tr, record.value.azimuth_deg.toFixed(1));

  const type = document.createElement("td");
  type.textContent = record.value.type.replace(/_/g, " ");
  type.style.textAlign = "left";
  tr.append(type);

  cell(tr, record.confidence.toFixed(3));

  const actions = document.createElement("td");
  const group = document.createElement("div");
  group.className = "choices";
  for (const decision of DECISIONS) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "choice";
    button.textContent = decision;
    button.setAttribute("aria-pressed", String(state.decisions.get(key)?.decision === decision));
    button.addEventListener("click", () => {
      const existing = state.decisions.get(key);
      if (existing?.decision === decision) {
        state.decisions.delete(key);
      } else {
        state.decisions.set(key, { run_id: run.id, md_m: record.where.md_m, decision });
      }
      for (const sibling of group.children) {
        sibling.setAttribute(
          "aria-pressed",
          String(state.decisions.get(key)?.decision === sibling.textContent),
        );
      }
      refreshDownload();
    });
    group.append(button);
  }
  actions.append(group);
  actions.style.textAlign = "right";
  tr.append(actions);
  return tr;
}

function refreshDownload() {
  const button = document.getElementById("download");
  const count = state.decisions.size;
  button.disabled = count === 0;
  button.textContent = count
    ? `Download ${count} decision(s) (.jsonl)`
    : "Download decisions (.jsonl)";
}

function asJsonl() {
  // The shape `ge_worker.reviews.Review.as_json` writes: one object per line,
  // keys sorted, so a file downloaded here can be appended to the service's
  // own review log and used for fine-tuning. `edit` would carry a `corrected`
  // value; this page offers accept and reject as decisions a reader can make
  // without an orientation of their own, so `corrected` is always null and an
  // `edit` here means "needs correcting" rather than a substituted value.
  const at = new Date().toISOString();
  return [...state.decisions.values()]
    .map((entry) =>
      JSON.stringify(
        {
          at,
          corrected: null,
          decision: entry.decision,
          md_m: entry.md_m,
          note: "reviewed in the Ground Eyes public demo",
          reviewer: "",
          run_id: entry.run_id,
        },
        Object.keys({
          at: 0,
          corrected: 0,
          decision: 0,
          md_m: 0,
          note: 0,
          reviewer: 0,
          run_id: 0,
        }).sort(),
      ),
    )
    .join("\n");
}

document.getElementById("download").addEventListener("click", () => {
  const blob = new Blob([`${asJsonl()}\n`], { type: "application/x-ndjson" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "ground-eyes-review.jsonl";
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
});

start();
