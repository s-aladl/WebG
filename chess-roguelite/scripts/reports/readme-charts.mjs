// Static SVG charts for the README and docs (light and dark variants for GitHub's
// <picture> element), drawn from persisted run data and experiment results. The README
// tables beside each chart are their table view.
//
//   node --experimental-strip-types scripts/reports/readme-charts.mjs --run training-runs/az-v1 --ratings training-runs/az-v1/ratings.json \
//     --experiments training-runs/experiments/exp-v1/results.json --ladder training-runs/experiments/ratings.json --output docs/images
// (--ratings comes from dashboard.mjs --ratings-out, --ladder from ratings.mjs --output.)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'

const { values } = parseArgs({ options: { run: { type: 'string' }, experiments: { type: 'string' }, ratings: { type: 'string' }, ladder: { type: 'string' }, output: { type: 'string', default: 'docs/images' } } })
const THEMES = {
  light: { surface: '#ffffff', ink: '#191919', ink2: '#666666', grid: '#e7e7e7', axis: '#c2c2c2', s: ['#257de0', '#f47230', '#00b894', '#f2a600'] },
  dark: { surface: '#191919', ink: '#efefef', ink2: '#9c9c9c', grid: '#303030', axis: '#474747', s: ['#338ced', '#e76624', '#00a888', '#d28e05'] },
}
const escape = text => String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'
function niceTicks(min, max, count = 5) {
  if (min === max) { min -= 1; max += 1 }
  const step0 = (max - min) / count, power = 10 ** Math.floor(Math.log10(step0))
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= step0) ?? power * 10
  const ticks = []
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) ticks.push(+t.toFixed(10))
  return { ticks, min: Math.min(min, ticks[0]), max: Math.max(max, ticks.at(-1)) }
}
const signed = v => `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(v))}`

/** Line chart with an optional 95% band on series 0 and labelled reference lines. */
function lineSvg(theme, { title, subtitle, xLabel, series, refs = [], yFormat = v => String(v), width = 760, height = 320 }) {
  const t = THEMES[theme], m = { top: 58, right: refs.length ? 120 : 40, bottom: 44, left: 56 }
  const w = width - m.left - m.right, h = height - m.top - m.bottom
  const points = series.flatMap(s => s.points)
  const xs = [...new Set(points.map(p => p.x))].sort((a, b) => a - b)
  const ys = points.flatMap(p => [p.y, p.lo ?? p.y, p.hi ?? p.y]).concat(refs.map(r => r.y))
  const y = niceTicks(Math.min(...ys), Math.max(...ys))
  const sx = v => m.left + (xs.length > 1 ? (v - xs[0]) / (xs.at(-1) - xs[0]) * w : w / 2)
  const sy = v => m.top + h - (v - y.min) / (y.max - y.min) * h
  let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" ${FONT}>`
  out += `<rect width="${width}" height="${height}" rx="10" fill="${t.surface}"/>`
  out += `<text x="${m.left}" y="24" font-size="15" font-weight="600" fill="${t.ink}">${escape(title)}</text>`
  out += `<text x="${m.left}" y="42" font-size="12" fill="${t.ink2}">${escape(subtitle)}</text>`
  for (const tick of y.ticks) {
    out += `<line x1="${m.left}" x2="${m.left + w}" y1="${sy(tick)}" y2="${sy(tick)}" stroke="${t.grid}"/>`
    out += `<text x="${m.left - 8}" y="${sy(tick) + 4}" text-anchor="end" font-size="11" fill="${t.ink2}">${escape(yFormat(tick))}</text>`
  }
  out += `<line x1="${m.left}" x2="${m.left + w}" y1="${m.top + h}" y2="${m.top + h}" stroke="${t.axis}"/>`
  const every = Math.max(1, Math.ceil(xs.length / 12))
  xs.forEach((x, i) => { if (!(i % every)) out += `<text x="${sx(x)}" y="${m.top + h + 18}" text-anchor="middle" font-size="11" fill="${t.ink2}">${x}</text>` })
  out += `<text x="${m.left + w / 2}" y="${height - 8}" text-anchor="middle" font-size="11" fill="${t.ink2}">${escape(xLabel)}</text>`
  for (const ref of refs) {
    out += `<line x1="${m.left}" x2="${m.left + w}" y1="${sy(ref.y)}" y2="${sy(ref.y)}" stroke="${t.axis}"/>`
    out += `<text x="${m.left + w + 6}" y="${sy(ref.y) + 4}" font-size="11" fill="${t.ink2}">${escape(ref.label)}</text>`
  }
  series.forEach((s, i) => {
    const color = t.s[s.slot ?? i]
    const banded = s.points.filter(p => p.lo !== undefined)
    if (s.band && banded.length > 1) out += `<path d="${banded.map((p, k) => `${k ? 'L' : 'M'}${sx(p.x)},${sy(p.hi)}`).join('')}${[...banded].reverse().map(p => `L${sx(p.x)},${sy(p.lo)}`).join('')}Z" fill="${color}" fill-opacity="0.12"/>`
    if (!s.dotsOnly && s.points.length > 1) out += `<path d="${s.points.map((p, k) => `${k ? 'L' : 'M'}${sx(p.x)},${sy(p.y)}`).join('')}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`
    for (const p of s.points) out += `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="4" fill="${color}" stroke="${t.surface}" stroke-width="2"/>`
  })
  // Legend (always for 2+ series), line keys in the series colour, text in ink.
  if (series.length > 1) {
    let lx = m.left + w - series.reduce((sum, s) => sum + 34 + s.name.length * 6.4, 0)
    for (const [i, s] of series.entries()) {
      out += `<line x1="${lx}" x2="${lx + 16}" y1="38" y2="38" stroke="${t.s[s.slot ?? i]}" stroke-width="2" stroke-linecap="round"/>`
      out += `<text x="${lx + 22}" y="42" font-size="12" fill="${t.ink2}">${escape(s.name)}</text>`
      lx += 34 + s.name.length * 6.4
    }
  }
  return `${out}</svg>\n`
}

/** Dot-and-whisker chart: one row per entry, a value with a 95% interval and a reference
 * line. Defaults draw match scores (0–1, reference 0.5); `legend` names the colour slots. */
function intervalsSvg(theme, { title, subtitle, rows, width = 760, domain = [0, 1], ticks = [0, 0.25, 0.5, 0.75, 1], reference = 0.5, tickFormat = String,
  axisLabel = 'Score (wins + half draws; 0.5 = even)', valueText = row => `${row.value.toFixed(2)} (${signed(row.elo)} Elo)`, legend = [] }) {
  const t = THEMES[theme], rowHeight = 30, m = { top: legend.length ? 76 : 58, right: 120, bottom: 40, left: 330 }
  const height = m.top + rows.length * rowHeight + m.bottom, w = width - m.left - m.right
  const sx = v => m.left + (v - domain[0]) / (domain[1] - domain[0]) * w
  let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" ${FONT}>`
  out += `<rect width="${width}" height="${height}" rx="10" fill="${t.surface}"/>`
  out += `<text x="16" y="24" font-size="15" font-weight="600" fill="${t.ink}">${escape(title)}</text>`
  out += `<text x="16" y="42" font-size="12" fill="${t.ink2}">${escape(subtitle)}</text>`
  let lx = 16
  for (const entry of legend) {
    out += `<circle cx="${lx + 5}" cy="57" r="5" fill="${t.s[entry.slot]}"/><text x="${lx + 16}" y="61" font-size="12" fill="${t.ink2}">${escape(entry.name)}</text>`
    lx += 34 + entry.name.length * 6.4
  }
  for (const tick of ticks) {
    out += `<line x1="${sx(tick)}" x2="${sx(tick)}" y1="${m.top - 6}" y2="${m.top + rows.length * rowHeight}" stroke="${tick === reference ? t.axis : t.grid}"/>`
    out += `<text x="${sx(tick)}" y="${m.top + rows.length * rowHeight + 16}" text-anchor="middle" font-size="11" fill="${t.ink2}">${escape(tickFormat(tick))}</text>`
  }
  out += `<text x="${m.left + w / 2}" y="${height - 8}" text-anchor="middle" font-size="11" fill="${t.ink2}">${escape(axisLabel)}</text>`
  rows.forEach((row, i) => {
    const cy = m.top + i * rowHeight + rowHeight / 2, color = t.s[row.slot ?? 0]
    out += `<text x="${m.left - 12}" y="${cy + 4}" text-anchor="end" font-size="12" fill="${t.ink}">${escape(row.label)}</text>`
    out += `<line x1="${sx(row.lo)}" x2="${sx(row.hi)}" y1="${cy}" y2="${cy}" stroke="${color}" stroke-width="2" stroke-linecap="round"/>`
    out += `<circle cx="${sx(row.value)}" cy="${cy}" r="5" fill="${color}" stroke="${t.surface}" stroke-width="2"/>`
    out += `<text x="${m.left + w + 10}" y="${cy + 4}" font-size="12" fill="${t.ink2}">${escape(valueText(row))}</text>`
  })
  return `${out}</svg>\n`
}

mkdirSync(values.output, { recursive: true })
const write = (name, render) => { for (const theme of Object.keys(THEMES)) writeFileSync(join(values.output, `${name}-${theme}.svg`), render(theme)) }
if (values.run && values.ratings && existsSync(values.ratings)) {
  // Ratings exported by the dashboard data (scripts/reports/dashboard.mjs --ratings-out).
  const data = JSON.parse(readFileSync(values.ratings, 'utf8'))
  const champion = data.iterations.map(i => ({ x: i.iteration, y: i.championRating?.elo, lo: i.championRating ? i.championRating.elo - 1.96 * i.championRating.se : undefined, hi: i.championRating ? i.championRating.elo + 1.96 * i.championRating.se : undefined })).filter(p => p.y !== undefined)
  const zero = data.champions.find(c => c.iteration === 0)?.rating
  if (zero) champion.unshift({ x: 0, y: zero.elo, lo: zero.elo - 1.96 * zero.se, hi: zero.elo + 1.96 * zero.se })
  // Only the anchor is a reference line. The run's games never pit the other pool agents
  // against each other, so their ratings here are indirect (through the champions'
  // results) and contradict their direct matches; the ladder chart has those.
  const refs = [{ y: 0, label: data.anchor }]
  write('elo', theme => lineSvg(theme, { title: 'Champion strength by training iteration', subtitle: `Bradley–Terry Elo from the run's gate and benchmark games, ${data.anchor} = 0; band: 95% interval`, xLabel: 'Iteration',
    series: [{ name: 'Champion', band: true, points: champion }], refs, yFormat: signed }))
  // Value generalization: the learner on the next iteration's unseen games against always predicting 0.
  const unseen = data.iterations.filter(i => i.train.unseenValue !== null)
  if (unseen.length) write('value-generalization', theme => lineSvg(theme, { title: 'Value head on unseen self-play games', subtitle: 'Mean squared error to the outcome; lower is better', xLabel: 'Model after iteration',
    series: [{ name: 'Network', points: unseen.map(i => ({ x: i.iteration - 1, y: i.train.unseenValue })) }, { name: 'Always predicting 0', points: unseen.map(i => ({ x: i.iteration - 1, y: i.train.unseenBaseline })) }],
    yFormat: v => v.toFixed(2) }))
}
if (values.experiments && existsSync(values.experiments)) {
  const { results } = JSON.parse(readFileSync(values.experiments, 'utf8'))
  const versus = opponent => results.filter(r => r.opponent === opponent)
  const rows = list => list.map(r => ({ label: r.label.replace(/^([A-Z0-9]+): /, '$1 · '), value: r.score, lo: r.ci95[0], hi: r.ci95[1], elo: r.elo, slot: 0 }))
  const configurations = list => list.filter(r => /^[A-C]\d?: /.test(r.label))
  if (versus('heuristic').length) write('experiments-heuristic', theme => intervalsSvg(theme, { title: 'Score against the heuristic AI', subtitle: 'Paired held-out seeds, colours balanced; whiskers: 95% bootstrap interval', rows: rows(configurations(versus('heuristic'))) }))
  const heads = results.filter(r => r.opponent.startsWith('mcts')).map(r => ({ ...r, label: r.short ?? r.label }))
  if (heads.length) write('experiments-ablations', theme => intervalsSvg(theme, { title: 'Head-to-head ablations (equal search budgets)', subtitle: 'Score of the first configuration; whiskers: 95% bootstrap interval', rows: rows(heads) }))
}
if (values.ladder && existsSync(values.ladder)) {
  // One rating list over all experiment games (scripts/evaluation/ratings.mjs --output). Random
  // never scored, so its rating is only bounded by the prior; it is left to the table.
  const data = JSON.parse(readFileSync(values.ladder, 'utf8'))
  const shown = data.ratings.filter(r => r.player !== 'random' && r.se !== null)
  const network = r => /ISMCTS|PIMC|policy only/.test(r.player)
  const rows = shown.map(r => ({ label: r.player, value: r.elo, lo: r.ci95[0], hi: r.ci95[1], slot: network(r) ? 0 : 1, se: r.se }))
  const scale = niceTicks(Math.min(...rows.map(r => r.lo)), Math.max(...rows.map(r => r.hi)))
  write('ladder', theme => intervalsSvg(theme, { title: 'Every agent on one rating scale', subtitle: `Bradley–Terry Elo over ${data.games.toLocaleString('en-US')} experiment games, ${data.anchor} = 0; whiskers: 95% interval`,
    rows, domain: [scale.min, scale.max], ticks: scale.ticks, reference: 0, tickFormat: signed, axisLabel: 'Elo relative to the anchor',
    valueText: row => row.se ? `${signed(row.value)} ± ${Math.round(1.96 * row.se)}` : `${signed(row.value)} (anchor)`, legend: [{ name: 'Network AI', slot: 0 }, { name: 'Hand-written AI', slot: 1 }] }))
}
console.log(`charts written to ${values.output}`)
