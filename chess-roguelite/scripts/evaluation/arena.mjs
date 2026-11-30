// Paired-colour evaluation on held-out seeds. Each seed is played twice with the
// focal agent as White and then Black (identical hands/rolls), through private
// observations only. Reports W/D/L, truncations, a bootstrap 95% interval over
// seed pairs, the Elo difference, invalid attempts, latency and search statistics.
//
//   node scripts/evaluation/arena.mjs --focal search --opponent heuristic --pairs 20 --seed eval-1
//   node scripts/evaluation/arena.mjs --focal mcts:sims=128 --focal-network champion.wcnet --opponent search --pairs 50
import { writeFileSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseArgs } from 'node:util'
import { pairedScore, pairScores } from '../lib/elo.mjs'
import { arena, loadWeights } from '../lib/pool.mjs'

const { values } = parseArgs({ options: {
  focal: { type: 'string', default: 'search' }, 'focal-weights': { type: 'string' }, 'focal-network': { type: 'string' }, 'focal-prior': { type: 'string' },
  opponent: { type: 'string', default: 'heuristic' }, 'opponent-weights': { type: 'string' }, 'opponent-network': { type: 'string' }, 'opponent-prior': { type: 'string' },
  pairs: { type: 'string', default: '20' }, seed: { type: 'string', default: 'arena' },
  workers: { type: 'string', default: '4' }, 'max-turns': { type: 'string', default: '120' }, 'max-actions': { type: 'string' },
  output: { type: 'string' }, help: { type: 'boolean', default: false },
} })
if (values.help) {
  console.log('Agents: random | heuristic | search[:nodes=600,depth=4,quiescence=4,cards=5,prior=25,ms=0] | net | mcts[:sims=128,worlds=8,belief=full,mode=ismcts|pimc,c=1.5,fpu=0.2,cap=200,ms=0]\n' +
    'Options: --focal SPEC --focal-weights FILE --focal-network FILE.wcnet --focal-prior FILE --opponent SPEC --opponent-weights FILE --opponent-network FILE --opponent-prior FILE\n' +
    '         --pairs N --seed S --workers N --max-turns N --max-actions N --output FILE')
  process.exit(0)
}
const maxTurns = Number(values['max-turns'])
const report = await arena({ focal: values.focal, focalWeights: loadWeights(values['focal-weights']), focalNetwork: values['focal-network'], focalPrior: values['focal-prior'],
  opponent: values.opponent, opponentWeights: loadWeights(values['opponent-weights']), opponentNetwork: values['opponent-network'], opponentPrior: values['opponent-prior'],
  pairs: Number(values.pairs), seed: values.seed, workers: Number(values.workers), maxTurns, maxActions: Number(values['max-actions'] ?? maxTurns * 5) })
report.paired = pairedScore(pairScores(report.records), `${values.seed}:paired`)
if (values.output) { mkdirSync(dirname(values.output), { recursive: true }); writeFileSync(values.output, `${JSON.stringify(report, null, 2)}\n`) }
const { records, ...summary } = report
console.log(JSON.stringify(summary, null, 2))
