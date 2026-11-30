// One Bradley–Terry rating list over every game of one or more experiment directories
// (matches written by scripts/evaluation/experiments.mjs), anchored at a named agent, with 95%
// intervals. Networks are identified by content (SHA-256), so a copy such as
// models/az-v1-champion-0003.wcnet rates as the same player as its source file; each
// network is named after the first file seen, in the order the directories are given.
//
//   node --experimental-strip-types scripts/evaluation/ratings.mjs --experiments training-runs/experiments/exp-v1 --experiments training-runs/experiments/cal-v1 --anchor "alpha-beta (600 nodes)"
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { describeAgent, networkNamer } from '../lib/agent-names.mjs'
import { bradleyTerry } from '../lib/elo.mjs'

const { values } = parseArgs({ options: { experiments: { type: 'string', multiple: true }, anchor: { type: 'string', default: 'alpha-beta (600 nodes)' }, output: { type: 'string' } } })
if (!values.experiments?.length) { console.log('Required: --experiments DIR [--experiments DIR ...] [--anchor NAME] [--output FILE]'); process.exit(1) }
const networkName = networkNamer()
const games = [], sources = []
for (const directory of values.experiments) {
  for (const file of readdirSync(directory).filter(name => name.endsWith('.json') && name !== 'results.json' && name !== 'ratings.json').sort()) {
    const match = JSON.parse(readFileSync(join(directory, file), 'utf8'))
    const a = describeAgent(match.focal, networkName(match.focalNetwork)), b = describeAgent(match.opponent, networkName(match.opponentNetwork))
    for (const record of match.records) games.push({ a, b, score: record.score ?? 0.5 })
    sources.push(join(directory, file))
  }
}
const ratings = bradleyTerry(games, values.anchor).map(entry => ({ ...entry, ci95: entry.se === null ? null : [entry.elo - 1.96 * entry.se, entry.elo + 1.96 * entry.se] }))
if (values.output) writeFileSync(values.output, `${JSON.stringify({ anchor: values.anchor, games: games.length, matches: sources.length, sources, ratings }, null, 2)}\n`)
for (const entry of ratings) console.log(`${entry.player.padEnd(48)} ${String(Math.round(entry.elo)).padStart(5)}  ±${String(Math.round(1.96 * (entry.se ?? 0))).padStart(4)}  (${entry.games} games)`)
