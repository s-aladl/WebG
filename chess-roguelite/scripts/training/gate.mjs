// Promotion gate: candidate vs champion on paired seeds (each seed twice, colours
// swapped), equal search budgets, no exploration noise. Pairs are played in batches;
// after --min-pairs, a GSPRT of H0: Elo 0 against H1: Elo +35 (a 55% score) stops early.
// If neither hypothesis is accepted by --pairs, batches continue to --max-pairs
// (additional games when inconclusive). At the cap, promote only if the score reaches
// --promote-score and the 95% interval excludes 0.5.
//
//   node --experimental-strip-types scripts/training/gate.mjs --candidate cand.wcnet --champion champ.wcnet --output gate.json
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseArgs } from 'node:util'
import { pairedScore, pairScores, sprt } from '../lib/elo.mjs'
import { arena } from '../lib/pool.mjs'

const { values } = parseArgs({ options: {
  candidate: { type: 'string' }, champion: { type: 'string' }, prior: { type: 'string' }, spec: { type: 'string', default: 'mcts:sims=128' },
  'champion-spec': { type: 'string' }, 'min-pairs': { type: 'string', default: '100' }, pairs: { type: 'string', default: '200' },
  'max-pairs': { type: 'string', default: '400' }, 'batch-pairs': { type: 'string', default: '50' }, elo0: { type: 'string', default: '0' },
  elo1: { type: 'string', default: '35' }, alpha: { type: 'string', default: '0.05' }, beta: { type: 'string', default: '0.05' },
  'promote-score': { type: 'string', default: '0.55' }, seed: { type: 'string', default: 'gate' }, workers: { type: 'string', default: '6' },
  'max-turns': { type: 'string', default: '200' }, output: { type: 'string' },
} })
if (!values.candidate || !values.champion || !values.output) { console.log('Required: --candidate FILE --champion FILE --output FILE'); process.exit(1) }
const n = key => Number(values[key])
const config = { spec: values.spec, championSpec: values['champion-spec'] ?? values.spec, minPairs: n('min-pairs'), pairs: n('pairs'), maxPairs: n('max-pairs'),
  batchPairs: n('batch-pairs'), elo0: n('elo0'), elo1: n('elo1'), alpha: n('alpha'), beta: n('beta'), promoteScore: n('promote-score'), maxTurns: n('max-turns') }
const records = [], batches = []
let decision = null, reason = null
const started = performance.now()
while (records.length / 2 < config.maxPairs) {
  const offset = records.length / 2
  const count = Math.min(config.batchPairs, config.maxPairs - offset)
  const report = await arena({ focal: config.spec, focalNetwork: values.candidate, focalPrior: values.prior, opponent: config.championSpec, opponentNetwork: values.champion,
    opponentPrior: values.prior, pairs: count, pairOffset: offset, seed: values.seed, workers: n('workers'), maxTurns: config.maxTurns, maxActions: config.maxTurns * 6, label: `gate pairs ${offset}-${offset + count}` })
  records.push(...report.records)
  const scores = pairScores(records), test = sprt(scores, config), summary = pairedScore(scores, `${values.seed}:bootstrap`)
  batches.push({ pairs: scores.length, score: summary.score, llr: test.llr })
  process.stderr.write(`gate: ${scores.length} pairs, score ${summary.score.toFixed(3)} [${summary.ci95.map(x => x.toFixed(3)).join(', ')}], LLR ${test.llr.toFixed(2)} (${test.lower.toFixed(2)}, ${test.upper.toFixed(2)})\n`)
  if (scores.length >= config.minPairs && test.decision) { decision = test.decision === 'H1' ? 'promote' : 'reject'; reason = `sprt-${test.decision}`; break }
  // At the standard size an undecided candidate scoring below even is not extended.
  if (scores.length >= config.pairs && summary.score < 0.5) { decision = 'reject'; reason = `score ${summary.score.toFixed(3)} < 0.5 at ${scores.length} pairs`; break }
}
const scores = pairScores(records), summary = pairedScore(scores, `${values.seed}:bootstrap`), test = sprt(scores, config)
if (!decision) {
  const promote = summary.score >= config.promoteScore && summary.ci95[0] > 0.5
  decision = promote ? 'promote' : 'reject'
  reason = `cap: score ${summary.score.toFixed(3)} vs ${config.promoteScore}, ci95 lower ${summary.ci95[0].toFixed(3)}`
}
const count = predicate => records.filter(predicate).length
const result = { format: 'wildcard-gate', candidate: values.candidate, champion: values.champion, config, decision, reason,
  games: records.length, wins: count(r => r.score === 1), draws: count(r => r.score === 0.5), losses: count(r => r.score === 0), truncations: count(r => r.score === null),
  ...summary, sprt: test, batches, seconds: +((performance.now() - started) / 1000).toFixed(1), records }
mkdirSync(dirname(values.output), { recursive: true })
writeFileSync(values.output, `${JSON.stringify(result, null, 2)}\n`)
const { records: _, ...printed } = result
console.log(JSON.stringify(printed))
