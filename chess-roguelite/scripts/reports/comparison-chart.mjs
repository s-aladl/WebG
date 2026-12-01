// The chart in the docs: trained networks against the alpha-beta search, one row per
// network, drawn from recorded matches (experiments.mjs or arena.mjs reports, written from
// the network's side). One SVG with its own light background, so it reads the same in light
// and dark themes.
//
//   node scripts/reports/comparison-chart.mjs \
//     --match "Network v1=training-runs/experiments/v1/network-vs-alpha-beta.json" \
//     --match "Network v2=training-runs/experiments/v2/network-vs-alpha-beta.json"
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseArgs } from 'node:util'

const { values } = parseArgs({ options: {
  match: { type: 'string', multiple: true },
  title: { type: 'string', default: 'Trained network vs alpha-beta search' },
  output: { type: 'string', default: 'docs/images/network-vs-alpha-beta.svg' },
} })
if (!values.match?.length) { console.log('Required: --match "Label=report.json" (repeat for more networks)'); process.exit(1) }

const rows = values.match.map(entry => {
  const split = entry.indexOf('=')
  if (split < 1) throw new Error(`Expected Label=report.json, got ${entry}`)
  const report = JSON.parse(readFileSync(entry.slice(split + 1), 'utf8'))
  // Games stopped at the turn cap count as draws, as they do in the score.
  const draws = report.draws + (report.truncations ?? 0)
  const games = report.wins + draws + report.losses
  if (!games) throw new Error(`${entry} has no finished games.`)
  // The report is from the network's side: its losses are the alpha-beta search's wins.
  return { label: entry.slice(0, split), network: report.wins, draws, alphaBeta: report.losses, games }
})
const games = rows[0].games
if (rows.some(row => row.games !== games)) throw new Error('Every network must play the same number of games.')

// The label column grows with the longest label (about 7.6 px per character of 14 px bold text).
const LABEL = Math.max(150, Math.ceil(Math.max(...rows.map(row => row.label.length)) * 7.6) + 20)
const WIDTH = 760, LEFT = 24, BAR_X = LEFT + LABEL, NUMBERS = 128, BAR = WIDTH - LEFT - BAR_X - NUMBERS
const TOP = 82, ROW = 30, GAP = 12
const COLOURS = { alphaBeta: '#2f6fd6', draws: '#a8adb4', network: '#e8862a', ink: '#1f2328', muted: '#59636e' }
const FONT = 'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"'
const escape = text => String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const height = TOP + rows.length * (ROW + GAP) + 46

const bars = rows.map((row, index) => {
  const y = TOP + index * (ROW + GAP)
  let x = BAR_X
  const segments = [['alphaBeta', row.alphaBeta], ['draws', row.draws], ['network', row.network]].map(([key, count]) => {
    const width = BAR * count / games
    const rect = width > 0 ? `<rect x="${x.toFixed(1)}" y="${y}" width="${width.toFixed(1)}" height="${ROW}" fill="${COLOURS[key]}"/>` : ''
    x += width
    return rect
  }).join('')
  const draws = row.draws ? `, drew ${row.draws}` : ''
  return `<text x="${LEFT}" y="${y + ROW / 2 + 5}" ${FONT} font-size="14" font-weight="600" fill="${COLOURS.ink}">${escape(row.label)}</text>
  ${segments}
  <text x="${BAR_X + BAR + 10}" y="${y + ROW / 2 + 5}" ${FONT} font-size="13" fill="${COLOURS.ink}">won ${row.network}${draws}</text>`
}).join('\n  ')

const legendY = height - 22
const legend = [['alphaBeta', 'Alpha-beta search won'], ['draws', 'Draw'], ['network', 'Network won']]
let legendX = BAR_X
const legendItems = legend.map(([key, text]) => {
  const item = `<rect x="${legendX}" y="${legendY - 11}" width="13" height="13" rx="2" fill="${COLOURS[key]}"/>
  <text x="${legendX + 19}" y="${legendY}" ${FONT} font-size="13" fill="${COLOURS.muted}">${escape(text)}</text>`
  legendX += 19 + text.length * 7.2 + 26
  return item
}).join('\n  ')

const subtitle = `${games} games per network against the alpha-beta search, on the same deals`
const summary = rows.map(row => `${row.label} won ${row.network}, drew ${row.draws} and lost ${row.alphaBeta}`).join('; ')
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${height}" viewBox="0 0 ${WIDTH} ${height}" role="img" aria-labelledby="title desc">
  <title id="title">${escape(values.title)}</title>
  <desc id="desc">${escape(`${subtitle}. ${summary}.`)}</desc>
  <rect x="0.5" y="0.5" width="${WIDTH - 1}" height="${height - 1}" rx="10" fill="#ffffff" stroke="#d0d7de"/>
  <text x="${LEFT}" y="38" ${FONT} font-size="20" font-weight="700" fill="${COLOURS.ink}">${escape(values.title)}</text>
  <text x="${LEFT}" y="62" ${FONT} font-size="14" fill="${COLOURS.muted}">${escape(subtitle)}</text>
  ${bars}
  ${legendItems}
</svg>
`
mkdirSync(dirname(values.output), { recursive: true })
writeFileSync(values.output, svg)
console.log(`${values.output}: ${summary} (${games} games each)`)
