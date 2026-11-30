// Benchmark one network-backed agent against the permanent opponent pool on paired
// held-out seeds (colours balanced, no exploration noise). Each opponent is described
// as { name, spec, network?, prior?, weights? } in a JSON pool file or the default pool.
//
//   node --experimental-strip-types scripts/evaluation/evaluate.mjs --network champion.wcnet --name iter-0003 --pairs 20 --output bench.json
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseArgs } from 'node:util'
import { pairedScore, pairScores } from '../lib/elo.mjs'
import { arena, loadWeights } from '../lib/pool.mjs'

const { values } = parseArgs({ options: {
  network: { type: 'string' }, name: { type: 'string', default: 'candidate' }, spec: { type: 'string', default: 'mcts:sims=128' },
  prior: { type: 'string' }, pool: { type: 'string' }, opponents: { type: 'string' }, pairs: { type: 'string', default: '20' },
  seed: { type: 'string', default: 'bench' }, workers: { type: 'string', default: '6' }, 'max-turns': { type: 'string', default: '200' },
  output: { type: 'string' },
} })
if (!values.network || !values.output) { console.log('Required: --network FILE --output FILE'); process.exit(1) }
const defaultPool = [
  { name: 'random', spec: 'random' },
  { name: 'heuristic', spec: 'heuristic' },
  { name: 'alpha-beta', spec: 'search:nodes=600' },
  { name: 'ppo-original', spec: 'net', network: 'training-runs/baselines/ppo-original.wcnet' },
]
let pool = values.pool ? JSON.parse(readFileSync(values.pool, 'utf8')) : defaultPool
if (values.opponents) { const wanted = new Set(values.opponents.split(',')); pool = pool.filter(entry => wanted.has(entry.name)) }
pool = pool.filter(entry => !entry.network || existsSync(entry.network))
const results = []
for (const opponent of pool) {
  const report = await arena({ focal: values.spec, focalNetwork: values.network, focalPrior: values.prior, opponent: opponent.spec, opponentNetwork: opponent.network,
    opponentPrior: opponent.prior, opponentWeights: loadWeights(opponent.weights), pairs: Number(values.pairs), seed: `${values.seed}:${opponent.name}`,
    workers: Number(values.workers), maxTurns: Number(values['max-turns']), maxActions: Number(values['max-turns']) * 6, label: `${values.name} vs ${opponent.name}` })
  const paired = pairedScore(pairScores(report.records), `${values.seed}:${opponent.name}:paired`)
  const { records, ...summary } = report
  // The pool name must win over the arena summary's spec string.
  results.push({ ...summary, opponent: opponent.name, opponentSpec: opponent.spec, paired,
    games: records.map(r => ({ a: values.name, b: opponent.name, score: r.score ?? 0.5, pair: r.pair, colour: r.focalColour, reason: r.reason, turns: r.turns })) })
  process.stderr.write(`${values.name} vs ${opponent.name}: ${summary.wins}-${summary.draws}-${summary.losses} (+${summary.truncations} capped), score ${paired.score.toFixed(3)}, Elo ${paired.elo.toFixed(0)} [${paired.eloCi95.map(x => x.toFixed(0)).join(', ')}]\n`)
}
mkdirSync(dirname(values.output), { recursive: true })
writeFileSync(values.output, `${JSON.stringify({ format: 'wildcard-benchmark', name: values.name, network: values.network, spec: values.spec, pairs: Number(values.pairs), results }, null, 2)}\n`)
console.log(JSON.stringify(results.map(({ games, ...rest }) => ({ opponent: rest.opponent, wins: rest.wins, draws: rest.draws, losses: rest.losses, truncations: rest.truncations, score: rest.paired.score, elo: rest.paired.elo, ci: rest.paired.eloCi95 }))))
