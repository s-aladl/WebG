// Fit the ISMCTS full-belief prior: expected hidden opponent artifacts by type, round
// bucket and opponent hand size, from seeded games of one agent against itself.
//
//   node --experimental-strip-types scripts/training/belief-prior.mjs --agent search:nodes=300 --games 40 --output models/belief-prior.json
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { parseArgs } from 'node:util'
import { emptyAccumulator, finalizePrior, mergeAccumulators } from '../../src/ai/network/mcts/beliefPrior.ts'
import { progress, runTasks } from '../lib/pool.mjs'

const { values } = parseArgs({ options: {
  agent: { type: 'string', default: 'search:nodes=300' }, network: { type: 'string' }, games: { type: 'string', default: '40' },
  seed: { type: 'string', default: 'belief-prior' }, workers: { type: 'string', default: '4' }, 'max-turns': { type: 'string', default: '200' },
  output: { type: 'string', default: 'models/belief-prior.json' },
} })
const tasks = Array.from({ length: Number(values.games) }, (_, index) => ({ type: 'belief', seed: `${values.seed}:${index}`, agent: values.agent, network: values.network,
  maxTurns: Number(values['max-turns']), maxActions: Number(values['max-turns']) * 6 }))
const results = await runTasks(tasks, Number(values.workers), progress('belief games'))
const accumulator = results.reduce((acc, result) => mergeAccumulators(acc, result.accumulator), emptyAccumulator())
const prior = finalizePrior(accumulator, `${values.agent} self-play, ${tasks.length} games, seed ${values.seed}`)
mkdirSync(dirname(values.output), { recursive: true })
writeFileSync(values.output, `${JSON.stringify(prior, null, 1)}\n`)
const mean = type => (prior.lambda[type].flat().reduce((a, b) => a + b, 0) / prior.lambda[type].flat().length).toFixed(3)
console.log(JSON.stringify({ output: values.output, source: prior.source, meanLambda: Object.fromEntries(Object.keys(prior.lambda).map(type => [type, mean(type)])) }))
