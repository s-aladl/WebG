// Paired comparison of two agents that played the same seeds against the same opponent
// (experiments.mjs matches sharing a `seed`): per seed pair, the difference of their
// scores, with a bootstrap 95% interval. A positive difference favours --a.
//
//   node scripts/evaluation/compare-matches.mjs --a training-runs/experiments/dist-v1/distilled-vs-heuristic.json --b training-runs/experiments/dist-v1/champion-vs-heuristic.json
import { readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { pairedScore } from '../lib/elo.mjs'

const { values } = parseArgs({ options: { a: { type: 'string' }, b: { type: 'string' } } })
if (!values.a || !values.b) { console.log('Required: --a MATCH.json --b MATCH.json (same seeds, same opponent)'); process.exit(1) }
const load = path => JSON.parse(readFileSync(path, 'utf8'))
const a = load(values.a), b = load(values.b)
if (a.seed !== b.seed) throw new Error(`The matches used different seeds (${a.seed}, ${b.seed}).`)
if (a.opponent !== b.opponent || (a.opponentNetwork ?? null) !== (b.opponentNetwork ?? null)) throw new Error('The matches had different opponents.')
const byPair = match => {
  const pairs = new Map()
  for (const record of match.records) pairs.set(record.pair, [...(pairs.get(record.pair) ?? []), record.score ?? 0.5])
  return new Map([...pairs].map(([pair, scores]) => [pair, scores.reduce((sum, score) => sum + score, 0) / scores.length]))
}
const scoresA = byPair(a), scoresB = byPair(b)
const shared = [...scoresA.keys()].filter(pair => scoresB.has(pair)).sort((x, y) => x - y)
const difference = pairedScore(shared.map(pair => scoresA.get(pair) - scoresB.get(pair)), `${a.seed}:difference`)
console.log(JSON.stringify({ seed: a.seed, opponent: a.opponent, pairs: shared.length, a: { agent: a.focal, network: a.focalNetwork ?? null, score: a.paired.score },
  b: { agent: b.focal, network: b.focalNetwork ?? null, score: b.paired.score }, difference: { mean: difference.score, se: difference.se, ci95: difference.ci95 } }, null, 2))
