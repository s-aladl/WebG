// Run a plan of controlled matches (scripts/evaluation/plans/exp-v1.json) on paired held-out
// seeds and collect W/D/L, score and Elo with 95% intervals, latency and search
// statistics into one results file (read by the dashboard and docs). Each match is saved
// as it finishes, so an interrupted run resumes; --only runs a subset by id.
//
//   node --experimental-strip-types scripts/evaluation/experiments.mjs --champion run/champions/champion-0007.wcnet --output training-runs/experiments/exp-v1
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { pairedScore, pairScores } from '../lib/elo.mjs'
import { arena } from '../lib/pool.mjs'

const { values } = parseArgs({ options: {
  plan: { type: 'string', default: 'scripts/evaluation/plans/exp-v1.json' }, champion: { type: 'string' }, original: { type: 'string', default: 'training-runs/baselines/ppo-original.wcnet' },
  prior: { type: 'string', default: 'models/belief-prior.json' }, output: { type: 'string' }, only: { type: 'string' }, pairs: { type: 'string' }, workers: { type: 'string', default: '10' },
} })
if (!values.output) { console.log('Required: --output DIR [--champion FILE] [--plan FILE] [--only id,id]'); process.exit(1) }
const plan = JSON.parse(readFileSync(values.plan, 'utf8'))
const resolve = network => network === '$champion' ? values.champion : network === '$original' ? values.original : network
const wanted = values.only ? new Set(values.only.split(',')) : null
mkdirSync(values.output, { recursive: true })
const pairs = Number(values.pairs ?? plan.pairs)
for (const match of plan.matches) {
  if (wanted && !wanted.has(match.id)) continue
  const file = join(values.output, `${match.id}.json`)
  if (existsSync(file)) continue
  const focalNetwork = resolve(match.focalNetwork), opponentNetwork = resolve(match.opponentNetwork)
  if ((match.focalNetwork && !focalNetwork) || (match.opponentNetwork && !opponentNetwork)) { process.stderr.write(`skip ${match.id}: needs --champion\n`); continue }
  // A match plays the seeds of its own id, or those of another match (`seed`), so two
  // agents can be compared on identical deals against the same opponent.
  const report = await arena({ focal: match.focal, focalNetwork, focalPrior: values.prior, opponent: match.opponent, opponentNetwork, opponentPrior: values.prior,
    pairs, seed: `${plan.seed}:${match.seed ?? match.id}`, workers: Number(values.workers), maxTurns: plan.maxTurns, maxActions: plan.maxTurns * 6, label: match.id })
  const paired = pairedScore(pairScores(report.records), `${plan.seed}:${match.id}:paired`)
  const { records, ...summary } = report
  writeFileSync(file, `${JSON.stringify({ ...match, focalNetwork, opponentNetwork, ...summary, paired, records }, null, 2)}\n`)
  process.stderr.write(`${match.id}: ${summary.wins}-${summary.draws}-${summary.losses} (+${summary.truncations}), score ${paired.score.toFixed(3)} [${paired.ci95.map(x => x.toFixed(3)).join(', ')}], Elo ${paired.elo.toFixed(0)}\n`)
}
// Collect every finished match (in plan order) into results.json for the dashboard.
const results = plan.matches.filter(match => existsSync(join(values.output, `${match.id}.json`))).map(match => {
  const r = JSON.parse(readFileSync(join(values.output, `${match.id}.json`), 'utf8'))
  return { id: r.id, label: match.label ?? r.label, short: match.short ?? null, focal: r.focal, opponent: r.opponent, focalNetwork: r.focalNetwork ?? null, opponentNetwork: r.opponentNetwork ?? null,
    games: r.games, wins: r.wins, draws: r.draws, losses: r.losses, truncations: r.truncations, score: r.paired.score, ci95: r.paired.ci95, elo: r.paired.elo, eloCi95: r.paired.eloCi95,
    msPerDecision: r.latency.focal.meanMs, opponentMsPerDecision: r.latency.opponent.meanMs, focalSearch: r.search?.focal ?? null, averageTurns: r.averageTurns }
})
writeFileSync(join(values.output, 'results.json'), `${JSON.stringify({ description: plan.description, pairs, seed: plan.seed, results }, null, 2)}\n`)
console.log(JSON.stringify(results.map(r => ({ id: r.id, score: +r.score.toFixed(3), ci: r.ci95.map(x => +x.toFixed(3)), elo: Math.round(r.elo) }))))
