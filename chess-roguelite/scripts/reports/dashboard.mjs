// Training dashboard: one self-contained HTML file (no network access, no dependencies)
// built from persisted run data (run.json, metrics.jsonl, gates/*.json and bench/*.json),
// so finished and running runs can be compared. Several --run directories become a
// run selector; --experiments adds the controlled-experiment table.
//
//   node --experimental-strip-types scripts/reports/dashboard.mjs --run training-runs/az-v1 --output training-runs/az-v1/dashboard.html
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { parseArgs } from 'node:util'
import { describeAgent, networkNamer } from '../lib/agent-names.mjs'
import { bradleyTerry } from '../lib/elo.mjs'

const { values } = parseArgs({ options: { run: { type: 'string', multiple: true }, output: { type: 'string' }, experiments: { type: 'string', multiple: true }, title: { type: 'string', default: 'Training dashboard' },
  'ratings-out': { type: 'string' } } })
if (!values.run?.length || !values.output) { console.log('Required: --run DIR [--run DIR ...] --output FILE [--experiments results.json ...]'); process.exit(1) }

const readJson = path => JSON.parse(readFileSync(path, 'utf8'))
const stem = path => basename(String(path)).replace(/\.wcnet$/, '')

function loadRun(directory) {
  const state = readJson(join(directory, 'run.json'))
  const metrics = existsSync(join(directory, 'metrics.jsonl'))
    ? readFileSync(join(directory, 'metrics.jsonl'), 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line)) : []
  // One record per iteration (a resumed iteration keeps its last record).
  const iterations = [...new Map(metrics.map(record => [record.iteration, record])).values()].sort((a, b) => a.iteration - b.iteration)
  const promotedAt = new Set(state.champions.map(entry => entry.iteration))
  const name = (label, iteration) => label === 'candidate' && promotedAt.has(iteration) ? `champion-${String(iteration).padStart(4, '0')}` : `${label}-${String(iteration).padStart(4, '0')}`
  const games = []
  const benchmarks = []
  const benchDir = join(directory, 'bench')
  if (existsSync(benchDir)) for (const file of readdirSync(benchDir).filter(f => f.endsWith('.json') && !f.endsWith('-pool.json')).sort()) {
    const bench = readJson(join(benchDir, file))
    const iteration = Number(bench.name.match(/(\d+)$/)?.[1] ?? 0)
    for (const result of bench.results) for (const game of result.games ?? []) games.push({ a: bench.name, b: game.b, score: game.score })
    benchmarks.push({ name: bench.name, iteration, results: bench.results.map(result => ({ opponent: result.opponent, wins: result.wins, draws: result.draws, losses: result.losses,
      truncations: result.truncations, games: (result.games ?? []).length, score: result.paired?.score ?? null, lo: result.paired?.ci95?.[0] ?? null, hi: result.paired?.ci95?.[1] ?? null,
      elo: result.paired?.elo ?? null, eloLo: result.paired?.eloCi95?.[0] ?? null, eloHi: result.paired?.eloCi95?.[1] ?? null })) })
  }
  const gateDir = join(directory, 'gates')
  if (existsSync(gateDir)) for (const file of readdirSync(gateDir).filter(f => f.endsWith('.json')).sort()) {
    const gate = readJson(join(gateDir, file))
    const iteration = Number(file.match(/(\d+)/)?.[1] ?? 0)
    for (const record of gate.records ?? []) games.push({ a: name('candidate', iteration), b: stem(gate.champion), score: record.score ?? 0.5 })
  }
  const players = new Set(games.flatMap(game => [game.a, game.b]))
  const anchor = ['alpha-beta', 'random', 'champion-0000'].find(player => players.has(player))
  let ratings = []
  try { ratings = anchor ? bradleyTerry(games, anchor) : [] } catch { ratings = [] }
  const rating = new Map(ratings.map(entry => [entry.player, entry]))
  const slim = record => ({
    iteration: record.iteration, time: record.time, seconds: record.seconds, promoted: record.promoted, champion: stem(record.champion),
    candidate: name('candidate', record.iteration), candidateRating: rating.get(name('candidate', record.iteration)) ?? null, championRating: rating.get(stem(record.champion)) ?? null,
    games: record.selfplay.games, samples: record.selfplay.samples, averageTurns: record.selfplay.averageTurns, outcomes: record.selfplay.outcomes, wins: record.selfplay.wins,
    performance: record.selfplay.performance,
    train: { policy: record.train.train.policy_loss, value: record.train.train.value_loss, kl: record.train.train.policy_kl, entropy: record.train.train.target_entropy,
      samplesPerSecond: record.train.train.samples_per_second, steps: record.train.train.steps, seconds: record.train.train.seconds, buffer: record.train.buffer.samples,
      validationPolicy: record.train.validation_after?.policy_loss ?? null, validationValue: record.train.validation_after?.value_loss ?? null,
      validationBaseline: record.train.validation_after?.value_baseline ?? null, rssMb: record.train.resources?.rss_mb ?? null, device: record.train.resources?.device ?? 'cpu',
      // The previous iteration's learner scored on this iteration's games before training on them.
      unseenPolicy: record.train.new_games_before?.policy_loss ?? null, unseenValue: record.train.new_games_before?.value_loss ?? null,
      unseenBaseline: record.train.new_games_before?.value_baseline ?? null },
    gate: { score: record.gate.score, lo: record.gate.ci95?.[0], hi: record.gate.ci95?.[1], elo: record.gate.elo, games: record.gate.games, decision: record.gate.decision,
      reason: record.gate.reason, llr: record.gate.sprt?.llr ?? null, seconds: record.gate.seconds },
  })
  return { name: basename(directory), status: { iteration: state.iteration, step: state.step, champion: stem(state.champion ?? ''), totals: state.totals, created: state.created },
    config: state.config, iterations: iterations.map(slim), benchmarks, anchor: anchor ?? null, ratings,
    champions: state.champions.map(entry => ({ iteration: entry.iteration, name: stem(entry.file), promoted: entry.promoted, gate: entry.gate ?? null, rating: rating.get(stem(entry.file)) ?? null })) }
}

// Experiment sets (results.json of scripts/evaluation/experiments.mjs), each named by its folder.
// Networks are named by content, so a copy (models/) reads as its source champion.
const sameNetwork = networkNamer()
const sets = (values.experiments ?? []).filter(path => existsSync(path)).map(path => ({ ...readJson(path), set: basename(dirname(path)) }))
const experiments = sets.length ? { sets: sets.map(set => ({ set: set.set, description: set.description ?? '' })), results: sets.flatMap(set => set.results.map(result => ({ ...result, set: set.set,
  focalName: describeAgent(result.focal, sameNetwork(result.focalNetwork)), opponentName: describeAgent(result.opponent, sameNetwork(result.opponentNetwork)) }))) } : null
const data = { generated: new Date().toISOString(), title: values.title, runs: values.run.map(loadRun), experiments }
const json = JSON.stringify(data).replace(/</g, '\\u003c')

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training dashboard</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --border: rgba(11,11,11,0.10); --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600;
  --good: #006c10; --critical: #dc3c3d; --wash: rgba(37,125,224,0.10);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
    --border: rgba(255,255,255,0.10); --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
    --good: #53c556; --critical: #dc3c3d; --wash: rgba(51,140,237,0.12);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
  --border: rgba(255,255,255,0.10); --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
  --good: #53c556; --critical: #dc3c3d; --wash: rgba(51,140,237,0.12);
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 28px 16px 64px; }
header h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
header p { margin: 0; color: var(--ink-2); }
.filters { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 20px 0; }
.filters label { color: var(--ink-2); font-size: 13px; }
select, button { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; }
button { cursor: pointer; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile, .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
.tile { padding: 14px 16px; min-width: 0; }
.tile .label { color: var(--ink-2); font-size: 12px; }
.tile .value { font-size: 24px; font-weight: 600; margin-top: 2px; overflow-wrap: anywhere; }
.tile .sub { color: var(--ink-2); font-size: 12px; }
.tile svg { display: block; margin-top: 6px; }
.grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
@media (max-width: 760px) { .grid2 { grid-template-columns: minmax(0, 1fr); } }
.card { padding: 16px 18px; margin-bottom: 16px; min-width: 0; }
.card h2 { font-size: 15px; font-weight: 600; margin: 0; }
.card .note { color: var(--ink-2); font-size: 12px; margin: 2px 0 10px; }
.chart { position: relative; width: 100%; }
.chart svg { display: block; overflow: visible; }
.chart:focus-visible { outline: 2px solid var(--s1); outline-offset: 4px; border-radius: 4px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 4px 0 6px; color: var(--ink-2); font-size: 12px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.tooltip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
  box-shadow: 0 6px 20px rgba(0,0,0,0.12); font-size: 12px; min-width: 140px; z-index: 2; display: none; }
.tooltip .head { color: var(--ink-2); margin-bottom: 4px; }
.tooltip .row { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.tooltip .row strong { font-variant-numeric: tabular-nums; }
.tooltip .row span { color: var(--ink-2); }
details { margin-top: 8px; }
summary { cursor: pointer; color: var(--ink-2); font-size: 12px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 12px; margin-top: 6px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink-2); font-weight: 500; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.yes { color: var(--good); font-weight: 600; }
.empty { color: var(--ink-2); padding: 24px 0; text-align: center; }
code { font-size: 12px; }
</style>
</head>
<body>
<main>
  <header><h1 id="title"></h1><p id="subtitle"></p></header>
  <div class="filters" id="filters"></div>
  <section class="tiles" id="tiles" aria-label="Summary"></section>
  <section class="card"><h2>Relative Elo</h2><p class="note" id="elo-note"></p><div id="elo"></div></section>
  <section class="card"><h2>Score against benchmark opponents</h2><p class="note">Each champion on the same held-out paired seeds; 1 = all wins, 0.5 = even.</p><div id="bench"></div></section>
  <div class="grid2">
    <section class="card"><h2>Policy loss</h2><p class="note">Cross-entropy to the search visit distribution.</p><div id="policy"></div></section>
    <section class="card"><h2>Value loss</h2><p class="note">Mean squared error to the game outcome (−1, 0, +1). Above the always-0 line on unseen games means the value head does not generalize.</p><div id="value"></div></section>
  </div>
  <section class="card"><h2>Iterations</h2><p class="note">Self-play, training and the promotion gate (GSPRT, H0: +0 Elo vs H1: +35 Elo).</p><div class="scroll" id="iterations"></div></section>
  <div class="grid2">
    <section class="card"><h2>Champion history</h2><div class="scroll" id="champions"></div></section>
    <section class="card"><h2>Latest benchmark</h2><div class="scroll" id="latest-bench"></div></section>
  </div>
  <section class="card" id="experiments-card" hidden><h2>Controlled experiments</h2><p class="note" id="experiments-note"></p><div class="scroll" id="experiments"></div></section>
  <section class="card"><h2>Configuration</h2><div class="scroll" id="config"></div></section>
</main>
<script type="application/json" id="data">${json}</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById('data').textContent);
const SVG = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, text) => { const node = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v); if (text !== undefined) node.textContent = text; return node; };
const svg = (tag, attrs = {}) => { const node = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v); return node; };
const fmt = (v, d = 2) => v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toLocaleString('en', { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtInt = v => v === null || v === undefined ? '–' : Math.round(v).toLocaleString('en');
const signed = v => v === null || v === undefined || Number.isNaN(v) ? '–' : (v >= 0 ? '+' : '−') + Math.abs(Math.round(v)).toLocaleString('en');
const color = slot => 'var(--s' + slot + ')';
function niceTicks(min, max, count = 5) {
  if (min === max) { min -= 1; max += 1; }
  const step0 = (max - min) / count, power = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= step0) || power * 10;
  const ticks = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) ticks.push(+t.toFixed(10));
  return { ticks, min: Math.min(min, ticks[0]), max: Math.max(max, ticks[ticks.length - 1]) };
}
function table(container, columns, rows) {
  const wrap = el('table');
  const head = el('tr');
  for (const c of columns) head.appendChild(el('th', c.num ? { class: 'num' } : {}, c.label));
  wrap.appendChild(el('thead')).appendChild(head);
  const body = wrap.appendChild(el('tbody'));
  for (const row of rows) {
    const tr = el('tr');
    for (const c of columns) { const td = el('td', c.num ? { class: 'num' } : {}); const value = c.value(row); if (value instanceof Node) td.appendChild(value); else td.textContent = value; tr.appendChild(td); }
    body.appendChild(tr);
  }
  container.appendChild(wrap);
}
// Line chart: series of {x, y, lo?, hi?}; one y-axis; hairline grid; 2px lines; 8px ringed
// markers; optional CI band (10% wash); labelled reference lines; crosshair tooltip that
// snaps to the nearest x (also by keyboard); legend for 2+ series; table view below.
function lineChart(container, { series, xLabel, yFormat = v => fmt(v), xFormat = v => String(v), refs = [], height = 240, band = false, domain }) {
  container.replaceChildren();
  const points = series.flatMap(s => s.points.filter(p => p.y !== null && p.y !== undefined && !Number.isNaN(p.y)));
  if (!points.length) { container.appendChild(el('div', { class: 'empty' }, 'No data yet.')); return; }
  if (series.length > 1) {
    const legend = el('div', { class: 'legend' });
    for (const s of series) { const item = el('span'); const key = svg('svg', { width: 16, height: 8 }); key.appendChild(svg('line', { x1: 1, y1: 4, x2: 15, y2: 4, stroke: color(s.slot), 'stroke-width': 2, 'stroke-linecap': 'round', ...(s.dotsOnly ? { 'stroke-dasharray': '0 0' } : {}) })); item.appendChild(key); item.appendChild(document.createTextNode(s.name)); legend.appendChild(item); }
    container.appendChild(legend);
  }
  const chart = el('div', { class: 'chart', tabindex: 0, role: 'img', 'aria-label': series.map(s => s.name).join(', ') + ' by ' + xLabel });
  container.appendChild(chart);
  const tooltip = el('div', { class: 'tooltip' });
  const xs = [...new Set(points.map(p => p.x))].sort((a, b) => a - b);
  const ys = points.flatMap(p => band && p.lo !== undefined ? [p.y, p.lo, p.hi] : [p.y]).concat(refs.map(r => r.y));
  const y = niceTicks(domain ? domain[0] : Math.min(...ys), domain ? domain[1] : Math.max(...ys));
  let focus = -1;
  function render() {
    const width = Math.max(280, chart.clientWidth || 600);
    const right = refs.length ? 104 : 56, m = { top: 12, right, bottom: 34, left: 52 };
    const w = width - m.left - m.right, h = height - m.top - m.bottom;
    const xMin = xs[0], xMax = xs[xs.length - 1];
    const sx = v => m.left + (xMax === xMin ? w / 2 : (v - xMin) / (xMax - xMin) * w);
    const sy = v => m.top + h - (v - y.min) / (y.max - y.min) * h;
    const root = svg('svg', { width, height, viewBox: '0 0 ' + width + ' ' + height });
    const clipId = 'clip' + Math.random().toString(36).slice(2);
    const clip = svg('clipPath', { id: clipId }); clip.appendChild(svg('rect', { x: m.left, y: m.top, width: w, height: h }));
    root.appendChild(svg('defs')).appendChild(clip);
    for (const t of y.ticks) {
      root.appendChild(svg('line', { x1: m.left, x2: m.left + w, y1: sy(t), y2: sy(t), stroke: 'var(--grid)', 'stroke-width': 1 }));
      const label = svg('text', { x: m.left - 8, y: sy(t) + 4, 'text-anchor': 'end', fill: 'var(--ink-2)', 'font-size': 11 }); label.textContent = yFormat(t); root.appendChild(label);
    }
    root.appendChild(svg('line', { x1: m.left, x2: m.left + w, y1: m.top + h, y2: m.top + h, stroke: 'var(--axis)', 'stroke-width': 1 }));
    const every = Math.max(1, Math.ceil(xs.length / Math.max(2, Math.floor(w / 56))));
    xs.forEach((v, i) => { if (i % every) return; const label = svg('text', { x: sx(v), y: m.top + h + 18, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 11 }); label.textContent = xFormat(v); root.appendChild(label); });
    const title = svg('text', { x: m.left + w / 2, y: height - 2, 'text-anchor': 'middle', fill: 'var(--ink-2)', 'font-size': 11 }); title.textContent = xLabel; root.appendChild(title);
    for (const r of refs) {
      root.appendChild(svg('line', { x1: m.left, x2: m.left + w, y1: sy(r.y), y2: sy(r.y), stroke: 'var(--axis)', 'stroke-width': 1 }));
      const label = svg('text', { x: m.left + w + 6, y: sy(r.y) + 4, fill: 'var(--ink-2)', 'font-size': 11 }); label.textContent = r.label; root.appendChild(label);
    }
    for (const s of series) {
      const pts = s.points.filter(p => p.y !== null && p.y !== undefined && !Number.isNaN(p.y));
      if (band && pts.some(p => p.lo !== undefined && p.lo !== null)) {
        const banded = pts.filter(p => p.lo !== null && p.lo !== undefined);
        const d = banded.map((p, i) => (i ? 'L' : 'M') + sx(p.x) + ',' + sy(p.hi)).join('') + banded.slice().reverse().map(p => 'L' + sx(p.x) + ',' + sy(p.lo)).join('') + 'Z';
        root.appendChild(svg('path', { d, fill: color(s.slot), 'fill-opacity': 0.10, stroke: 'none', 'clip-path': 'url(#' + clipId + ')' }));
      }
      if (!s.dotsOnly && pts.length > 1) root.appendChild(svg('path', { d: pts.map((p, i) => (i ? 'L' : 'M') + sx(p.x) + ',' + sy(p.y)).join(''), fill: 'none', stroke: color(s.slot), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      for (const p of pts) root.appendChild(svg('circle', { cx: sx(p.x), cy: sy(p.y), r: 4, fill: color(s.slot), stroke: 'var(--surface)', 'stroke-width': 2 }));
      if (series.length <= 4 && pts.length && !s.dotsOnly) {
        const last = pts[pts.length - 1];
        const label = svg('text', { x: sx(last.x) + 8, y: sy(last.y) + 4, fill: 'var(--ink-2)', 'font-size': 11 }); label.textContent = s.label ?? ''; if (s.label) root.appendChild(label);
      }
    }
    const cross = svg('line', { y1: m.top, y2: m.top + h, stroke: 'var(--axis)', 'stroke-width': 1, visibility: 'hidden' });
    root.appendChild(cross);
    const hit = svg('rect', { x: m.left, y: m.top, width: w, height: h, fill: 'transparent' });
    root.appendChild(hit);
    function show(index) {
      if (index < 0) { cross.setAttribute('visibility', 'hidden'); tooltip.style.display = 'none'; return; }
      const xv = xs[index];
      cross.setAttribute('x1', sx(xv)); cross.setAttribute('x2', sx(xv)); cross.setAttribute('visibility', 'visible');
      tooltip.replaceChildren(el('div', { class: 'head' }, xLabel + ' ' + xFormat(xv)));
      for (const s of series) {
        const p = s.points.find(q => q.x === xv); if (!p || p.y === null || p.y === undefined) continue;
        const row = el('div', { class: 'row' }); const key = svg('svg', { width: 12, height: 8 }); key.appendChild(svg('line', { x1: 1, y1: 4, x2: 11, y2: 4, stroke: color(s.slot), 'stroke-width': 2, 'stroke-linecap': 'round' }));
        row.appendChild(key); row.appendChild(el('strong', {}, yFormat(p.y) + (p.lo !== undefined && p.lo !== null ? ' [' + yFormat(p.lo) + ', ' + yFormat(p.hi) + ']' : ''))); row.appendChild(el('span', {}, s.name)); tooltip.appendChild(row);
      }
      tooltip.style.display = 'block';
      const left = Math.min(width - tooltip.offsetWidth - 4, Math.max(0, sx(xv) + 12));
      tooltip.style.left = left + 'px'; tooltip.style.top = (m.top + 4) + 'px';
    }
    hit.addEventListener('pointermove', event => {
      const box = root.getBoundingClientRect(), px = event.clientX - box.left;
      let best = 0; xs.forEach((v, i) => { if (Math.abs(sx(v) - px) < Math.abs(sx(xs[best]) - px)) best = i; });
      focus = best; show(best);
    });
    hit.addEventListener('pointerleave', () => show(-1));
    chart.onkeydown = event => { if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') { focus = Math.max(0, Math.min(xs.length - 1, (focus < 0 ? 0 : focus + (event.key === 'ArrowRight' ? 1 : -1)))); show(focus); event.preventDefault(); } };
    chart.onfocus = () => { focus = focus < 0 ? xs.length - 1 : focus; show(focus); };
    chart.onblur = () => show(-1);
    chart.replaceChildren(root, tooltip);
  }
  render();
  new ResizeObserver(() => render()).observe(chart);
  const details = el('details'); details.appendChild(el('summary', {}, 'Table view'));
  const scroll = el('div', { class: 'scroll' }); details.appendChild(scroll);
  table(scroll, [{ label: xLabel, value: r => xFormat(r) }, ...series.map(s => ({ label: s.name, num: true, value: r => { const p = s.points.find(q => q.x === r); return p && p.y !== null && p.y !== undefined ? yFormat(p.y) + (p.lo !== undefined && p.lo !== null ? ' [' + yFormat(p.lo) + ', ' + yFormat(p.hi) + ']' : '') : '–'; } }))], xs);
  container.appendChild(details);
}
function sparkline(values) {
  const node = svg('svg', { width: 120, height: 24, 'aria-hidden': 'true' });
  const v = values.filter(x => x !== null && x !== undefined && !Number.isNaN(x));
  if (v.length < 2) return node;
  const min = Math.min(...v), max = Math.max(...v), sx = i => 2 + i * 116 / (v.length - 1), sy = x => 21 - (max === min ? 9 : (x - min) / (max - min) * 18);
  node.appendChild(svg('path', { d: v.map((x, i) => (i ? 'L' : 'M') + sx(i) + ',' + sy(x)).join(''), fill: 'none', stroke: 'var(--axis)', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  node.appendChild(svg('circle', { cx: sx(v.length - 1), cy: sy(v[v.length - 1]), r: 3, fill: 'var(--s1)' }));
  return node;
}
function tile(container, label, value, sub, trend) {
  const node = el('div', { class: 'tile' });
  node.appendChild(el('div', { class: 'label' }, label)); node.appendChild(el('div', { class: 'value' }, value));
  if (sub) node.appendChild(el('div', { class: 'sub' }, sub));
  if (trend) node.appendChild(sparkline(trend));
  container.appendChild(node);
}
function renderRun(run) {
  document.getElementById('title').textContent = DATA.title + ': ' + run.name;
  const created = run.status.created ? new Date(run.status.created).toLocaleString() : '';
  document.getElementById('subtitle').textContent = 'Started ' + created + ' · iteration ' + run.status.iteration + ' complete, next step: ' + run.status.step + ' · generated ' + new Date(DATA.generated).toLocaleString();
  const its = run.iterations, last = its[its.length - 1];
  const tiles = document.getElementById('tiles'); tiles.replaceChildren();
  const champion = run.champions[run.champions.length - 1];
  tile(tiles, 'Iterations completed', fmtInt(run.status.iteration), its.length ? its.filter(i => i.promoted).length + ' promotions' : 'none yet');
  tile(tiles, 'Self-play games', fmtInt(run.status.totals.games), fmtInt(run.status.totals.decisions) + ' recorded decisions', its.map(i => i.games));
  tile(tiles, 'Champion from iteration', champion ? String(champion.iteration) : '–', champion && champion.rating ? signed(champion.rating.elo) + ' Elo vs ' + run.anchor + ' (95% ±' + fmtInt(1.96 * (champion.rating.se || 0)) + ')' : 'not benchmarked yet');
  tile(tiles, 'Self-play games / s', last ? fmt(last.performance.gamesPerSecond, 3) : '–', last ? last.performance.workers + ' workers' : '', its.map(i => i.performance.gamesPerSecond));
  tile(tiles, 'Search simulations / s', last ? fmtInt(last.performance.simulationsPerSecond) : '–', last ? fmt(last.performance.meanSearchMs, 1) + ' ms mean search' : '', its.map(i => i.performance.simulationsPerSecond));
  tile(tiles, 'Network evaluations / s', last ? fmtInt(last.performance.evaluationsPerSecond) : '–', last ? 'cache hits ' + fmtInt(last.performance.networkCacheHits) : '', its.map(i => i.performance.evaluationsPerSecond));
  tile(tiles, 'Training samples / s', last ? fmtInt(last.train.samplesPerSecond) : '–', last ? last.train.steps + ' steps on ' + last.train.device : '', its.map(i => i.train.samplesPerSecond));
  tile(tiles, 'CPU and memory', last ? Math.round(100 * last.performance.machineCpuUtilization) + '% CPU' : '–', last ? fmt(last.performance.memoryUsedGB, 1) + ' of ' + fmt(last.performance.memoryTotalGB, 1) + ' GB used; trainer ' + fmtInt(last.train.rssMb) + ' MB' : '');
  // Elo progression: champion after each iteration (band = 95% CI), candidates as dots.
  document.getElementById('elo-note').textContent = run.anchor ? 'Bradley–Terry ratings from every benchmark and gate game, anchored at ' + run.anchor + ' = 0. Band and brackets: 95% interval. ' +
    'The other pool agents only play the champions here, never each other, so their ratings are indirect and not drawn; the controlled experiments measure them directly.' : 'No rated games yet.';
  // Only the anchor is a reference line: an indirect pool rating (heuristic vs alpha-beta
  // through the champions' results) contradicts their direct match.
  const refs = run.anchor ? [{ y: 0, label: run.anchor }] : [];
  const point = rating => rating ? { y: rating.elo, lo: rating.elo - 1.96 * (rating.se || 0), hi: rating.elo + 1.96 * (rating.se || 0) } : { y: null };
  const zero = run.champions.find(c => c.iteration === 0);
  lineChart(document.getElementById('elo'), { xLabel: 'Iteration', band: true, yFormat: v => signed(v), refs, series: [
    // No direct end label here: the right edge carries the reference-line labels; the legend names the series.
    { name: 'Champion', slot: 1, points: [...(zero && zero.rating ? [{ x: 0, ...point(zero.rating) }] : []), ...its.map(i => ({ x: i.iteration, ...point(i.championRating) }))] },
    { name: 'Candidate (gate)', slot: 2, dotsOnly: true, points: its.map(i => ({ x: i.iteration, ...point(i.candidateRating), lo: undefined, hi: undefined })) },
  ] });
  // Benchmark scores per champion and opponent.
  const opponents = [...new Set(run.benchmarks.flatMap(b => b.results.map(r => r.opponent)))].filter(o => ['random', 'heuristic', 'alpha-beta', 'ppo-original'].includes(o));
  const slotOf = { 'alpha-beta': 1, heuristic: 2, random: 3, 'ppo-original': 4 };
  lineChart(document.getElementById('bench'), { xLabel: 'Champion iteration', domain: [0, 1], yFormat: v => fmt(v, 2), series: opponents.map(o => ({ name: 'vs ' + o, label: o, slot: slotOf[o],
    points: run.benchmarks.map(b => { const r = b.results.find(x => x.opponent === o); return { x: b.iteration, y: r ? r.score : null, lo: r ? r.lo : null, hi: r ? r.hi : null }; }).sort((a, b) => a.x - b.x) })) });
  // Unseen games: the model after iteration i-1, scored on iteration i's new games.
  const unseen = key => its.filter(i => i.train[key] !== null).map(i => ({ x: i.iteration - 1, y: i.train[key] }));
  lineChart(document.getElementById('policy'), { xLabel: 'Iteration', series: [
    { name: 'Training (mean over updates)', label: 'train', slot: 1, points: its.map(i => ({ x: i.iteration, y: i.train.policy })) },
    { name: 'Held-out games', label: 'held-out', slot: 2, points: its.map(i => ({ x: i.iteration, y: i.train.validationPolicy })) },
    { name: 'Next iteration\\'s games (unseen)', label: 'unseen', slot: 3, points: unseen('unseenPolicy') } ] });
  lineChart(document.getElementById('value'), { xLabel: 'Iteration', series: [
    { name: 'Training (mean over updates)', label: 'train', slot: 1, points: its.map(i => ({ x: i.iteration, y: i.train.value })) },
    { name: 'Held-out games', label: 'held-out', slot: 2, points: its.map(i => ({ x: i.iteration, y: i.train.validationValue })) },
    { name: 'Next iteration\\'s games (unseen)', label: 'unseen', slot: 3, points: unseen('unseenValue') },
    { name: 'Always predicting 0', label: 'baseline', slot: 4, points: its.filter(i => i.train.unseenBaseline !== null).map(i => ({ x: i.iteration - 1, y: i.train.unseenBaseline })) } ] });
  const iterations = document.getElementById('iterations'); iterations.replaceChildren();
  if (!its.length) iterations.appendChild(el('div', { class: 'empty' }, 'No completed iterations yet.'));
  else table(iterations, [
    { label: 'Iteration', value: r => String(r.iteration) }, { label: 'Games', num: true, value: r => fmtInt(r.games) }, { label: 'Decisions', num: true, value: r => fmtInt(r.samples) },
    { label: 'Avg turns', num: true, value: r => fmt(r.averageTurns, 1) }, { label: 'W / B wins', num: true, value: r => r.wins.w + ' / ' + r.wins.b },
    { label: 'Policy loss', num: true, value: r => fmt(r.train.policy, 3) }, { label: 'Value loss', num: true, value: r => fmt(r.train.value, 3) },
    { label: 'Buffer', num: true, value: r => fmtInt(r.train.buffer) }, { label: 'Gate score [95%]', num: true, value: r => fmt(r.gate.score, 3) + ' [' + fmt(r.gate.lo, 2) + ', ' + fmt(r.gate.hi, 2) + ']' },
    { label: 'Gate games', num: true, value: r => fmtInt(r.gate.games) }, { label: 'LLR', num: true, value: r => fmt(r.gate.llr, 2) },
    { label: 'Decision', value: r => { const s = el('span', r.promoted ? { class: 'yes' } : {}, r.promoted ? '✓ promoted' : r.gate.decision); s.title = r.gate.reason || ''; return s; } },
    { label: 'Hours', num: true, value: r => fmt(r.seconds / 3600, 2) },
  ], its);
  const champs = document.getElementById('champions'); champs.replaceChildren();
  table(champs, [{ label: 'Champion', value: r => r.name }, { label: 'Promoted', value: r => r.promoted ? new Date(r.promoted).toLocaleString() : '–' },
    { label: 'Gate score', num: true, value: r => r.gate ? fmt(r.gate.score, 3) + ' (' + r.gate.games + ' games)' : 'initial' },
    { label: 'Elo [95%]', num: true, value: r => r.rating ? signed(r.rating.elo) + ' ±' + fmtInt(1.96 * (r.rating.se || 0)) : '–' }], run.champions);
  const latest = run.benchmarks.slice().sort((a, b) => a.iteration - b.iteration).pop();
  const lb = document.getElementById('latest-bench'); lb.replaceChildren();
  if (!latest) lb.appendChild(el('div', { class: 'empty' }, 'No benchmark yet.'));
  else { lb.appendChild(el('p', { class: 'note' }, latest.name + ' (paired seeds, colours balanced, no exploration noise)'));
    table(lb, [{ label: 'Opponent', value: r => r.opponent }, { label: 'W–D–L (+capped)', num: true, value: r => r.wins + '–' + r.draws + '–' + r.losses + (r.truncations ? ' (+' + r.truncations + ')' : '') },
      { label: 'Score [95%]', num: true, value: r => fmt(r.score, 3) + ' [' + fmt(r.lo, 2) + ', ' + fmt(r.hi, 2) + ']' }, { label: 'Elo [95%]', num: true, value: r => signed(r.elo) + ' [' + signed(r.eloLo) + ', ' + signed(r.eloHi) + ']' }], latest.results); }
  const config = document.getElementById('config'); config.replaceChildren();
  table(config, [{ label: 'Setting', value: r => r[0] }, { label: 'Value', value: r => typeof r[1] === 'object' ? JSON.stringify(r[1]) : String(r[1]) }], Object.entries(run.config));
}
function renderExperiments() {
  const experiments = DATA.experiments; if (!experiments) return;
  document.getElementById('experiments-card').hidden = false;
  const note = document.getElementById('experiments-note'); note.textContent = '';
  experiments.sets.forEach((set, i) => { if (i) note.appendChild(document.createElement('br')); note.appendChild(el('strong', {}, set.set + ': ')); note.appendChild(document.createTextNode(set.description)) });
  table(document.getElementById('experiments'), [{ label: 'Set', value: r => r.set }, { label: 'Experiment', value: r => r.label }, { label: 'Agent', value: r => r.focalName }, { label: 'Opponent', value: r => r.opponentName },
    { label: 'Games', num: true, value: r => fmtInt(r.games) }, { label: 'W–D–L (+capped)', num: true, value: r => r.wins + '–' + r.draws + '–' + r.losses + (r.truncations ? ' (+' + r.truncations + ')' : '') },
    { label: 'Score [95%]', num: true, value: r => fmt(r.score, 3) + ' [' + fmt(r.ci95[0], 2) + ', ' + fmt(r.ci95[1], 2) + ']' }, { label: 'Elo [95%]', num: true, value: r => signed(r.elo) + ' [' + signed(r.eloCi95[0]) + ', ' + signed(r.eloCi95[1]) + ']' },
    { label: 'ms / decision', num: true, value: r => fmt(r.msPerDecision, 0) }], experiments.results);
}
const filters = document.getElementById('filters');
if (DATA.runs.length > 1) {
  const label = el('label', { for: 'run' }, 'Run'); const select = el('select', { id: 'run' });
  DATA.runs.forEach((run, i) => select.appendChild(el('option', { value: i }, run.name)));
  select.onchange = () => renderRun(DATA.runs[Number(select.value)]);
  filters.append(label, select);
}
if (location.hash === '#light' || location.hash === '#dark') document.documentElement.dataset.theme = location.hash.slice(1);
const theme = el('button', { type: 'button' }, 'Toggle theme');
theme.onclick = () => { const root = document.documentElement; const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; root.dataset.theme = dark ? 'light' : 'dark'; };
filters.appendChild(theme);
renderRun(DATA.runs[0]);
renderExperiments();
</script>
</body>
</html>
`
mkdirSync(dirname(values.output), { recursive: true })
writeFileSync(values.output, html)
// The first run's computed series (ratings per iteration), for scripts/reports/readme-charts.mjs.
if (values['ratings-out']) writeFileSync(values['ratings-out'], `${JSON.stringify(data.runs[0], null, 1)}\n`)
console.log(`${values.output}: ${data.runs.map(run => `${run.name} (${run.iterations.length} iterations)`).join(', ')}`)
