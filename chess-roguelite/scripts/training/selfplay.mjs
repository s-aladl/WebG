// Self-play data generation: the network plays both seats with ISMCTS; every searched
// decision becomes a training sample (observation, proposals, visit distribution,
// outcome). Games are split into tasks of --games-per-task games; each task writes one
// replay shard, so an interrupted run resumes by skipping finished shards.
//
//   node --experimental-strip-types scripts/training/selfplay.mjs --network champion.wcnet --games 500 --output run/selfplay/iter-0001
import { existsSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs'
import { cpus, totalmem, freemem } from 'node:os'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { emptyAccumulator, finalizePrior, mergeAccumulators } from '../../src/ai/network/mcts/beliefPrior.ts'
import { DEFAULT_MCTS } from '../../src/ai/network/mcts/ismcts.ts'
import { DEFAULT_SELF_PLAY } from '../../src/ai/network/selfplay.ts'
import { progress, runTasks } from '../lib/pool.mjs'
import { readShard, writeShard } from '../lib/replay.mjs'

const { values } = parseArgs({ options: {
  network: { type: 'string' }, prior: { type: 'string' }, output: { type: 'string' }, games: { type: 'string', default: '500' },
  'games-per-task': { type: 'string', default: '4' }, workers: { type: 'string', default: '6' }, seed: { type: 'string', default: 'selfplay' },
  sims: { type: 'string' }, worlds: { type: 'string' }, belief: { type: 'string' }, mode: { type: 'string' }, c: { type: 'string' }, fpu: { type: 'string' },
  noise: { type: 'string' }, alpha: { type: 'string' }, 'temperature-turns': { type: 'string' }, 'full-search': { type: 'string' }, 'fast-sims': { type: 'string' },
  'resign-threshold': { type: 'string' }, 'resign-check': { type: 'string' }, 'max-turns': { type: 'string' }, help: { type: 'boolean', default: false },
} })
if (values.help || !values.network || !values.output) {
  console.log('Required: --network FILE --output DIR. Options: --games N --games-per-task N --workers N --seed S --prior FILE --sims N --worlds N --belief none|hand|full\n' +
    '  --mode ismcts|pimc --c F --fpu F --noise F --alpha F --temperature-turns N --full-search F --fast-sims N --resign-threshold F --resign-check F --max-turns N')
  process.exit(values.help ? 0 : 1)
}
const number = (key, fallback) => values[key] === undefined ? fallback : Number(values[key])
const maxTurns = number('max-turns', DEFAULT_SELF_PLAY.maxTurns)
const settings = {
  ...DEFAULT_SELF_PLAY,
  search: { ...DEFAULT_MCTS, dirichletEpsilon: 0.25, simulations: number('sims', 128), worlds: number('worlds', DEFAULT_MCTS.worlds), belief: values.belief ?? DEFAULT_MCTS.belief,
    mode: values.mode ?? 'ismcts', cPuct: number('c', DEFAULT_MCTS.cPuct), fpuReduction: number('fpu', DEFAULT_MCTS.fpuReduction), dirichletEpsilon: number('noise', 0.25),
    dirichletAlpha: number('alpha', DEFAULT_MCTS.dirichletAlpha), maxTurns },
  temperatureTurns: number('temperature-turns', DEFAULT_SELF_PLAY.temperatureTurns), fullSearchProbability: number('full-search', 1), fastSimulations: number('fast-sims', 32),
  resignThreshold: number('resign-threshold', 0), resignCheckFraction: number('resign-check', DEFAULT_SELF_PLAY.resignCheckFraction), maxTurns, maxActions: maxTurns * 6,
}
const games = Number(values.games), perTask = Math.max(1, Number(values['games-per-task']))
mkdirSync(values.output, { recursive: true })
const shard = index => join(values.output, `shard-${String(index).padStart(4, '0')}.wcrb`)
const tasks = []
for (let start = 0, index = 0; start < games; start += perTask, index++) {
  if (existsSync(shard(index))) continue
  tasks.push({ index, task: { type: 'selfplay', network: values.network, prior: values.prior, settings,
    seeds: Array.from({ length: Math.min(perTask, games - start) }, (_, k) => `${values.seed}:${start + k}`) } })
}
const skipped = Math.ceil(games / perTask) - tasks.length
if (skipped) process.stderr.write(`resuming: ${skipped} finished shards kept\n`)
const started = performance.now(), cpuStart = cpus().map(cpu => cpu.times)
const results = await runTasks(tasks.map(entry => entry.task), Number(values.workers), progress('self-play tasks'), (result, id) => {
  writeShard(shard(tasks[id].index), result.games, { network: values.network, settings, seeds: tasks[id].task.seeds })
  // Written: keep only counts in memory.
  for (const game of result.games) { game.sampleCount = game.samples.length; game.samples = [] }
})
const wall = (performance.now() - started) / 1000
const cpuEnd = cpus().map(cpu => cpu.times)
const busy = cpuEnd.reduce((sum, t, i) => sum + (t.user + t.sys + t.irq) - (cpuStart[i].user + cpuStart[i].sys + cpuStart[i].irq), 0)
const idle = cpuEnd.reduce((sum, t, i) => sum + t.idle - cpuStart[i].idle, 0)

// Game statistics cover every shard on disk (so a resumed run reports all its games);
// performance figures cover this invocation.
const finished = readdirSync(values.output).filter(name => /^shard-\d+\.wcrb$/.test(name)).sort()
  .flatMap(name => readShard(join(values.output, name)).header.games)
const all = finished.map(game => ({ ...game, sampleCount: game.samples }))
const current = results.flatMap(result => result.games)
const accumulator = results.reduce((acc, result) => mergeAccumulators(acc, result.accumulator), emptyAccumulator())
const sum = key => current.reduce((total, game) => total + game[key], 0)
const outcomes = {}
for (const game of all) { const key = game.result.reason ?? 'unknown'; outcomes[key] = (outcomes[key] ?? 0) + 1 }
const wins = { w: all.filter(g => g.result.winner === 'w').length, b: all.filter(g => g.result.winner === 'b').length }
const checks = all.filter(game => game.wouldResign)
const falseResign = checks.filter(game => (game.wouldResign.w && game.result.winner !== 'b') || (game.wouldResign.b && game.result.winner !== 'w')).length
const searchSeconds = sum('searchMs') / 1000
const summary = {
  format: 'wildcard-selfplay-summary', network: values.network, prior: values.prior ?? null, seed: values.seed, settings,
  games: all.length, resumedShards: skipped, samples: all.reduce((total, game) => total + game.sampleCount, 0), outcomes, wins,
  averageTurns: all.length ? all.reduce((total, game) => total + game.turns, 0) / all.length : 0, invalidActions: all.reduce((total, game) => total + game.invalidActions, 0),
  resignation: { checked: checks.length, falsePositives: falseResign, resigned: all.filter(g => g.resigned).length },
  performance: {
    games: current.length, wallSeconds: +wall.toFixed(1), workers: Number(values.workers), gamesPerSecond: +(current.length / wall).toFixed(4),
    searches: sum('searches'), simulations: sum('simulations'), evaluations: sum('evaluations'), nodes: sum('nodes'),
    simulationsPerSecond: +(sum('simulations') / wall).toFixed(1), evaluationsPerSecond: +(sum('evaluations') / wall).toFixed(1),
    simulationsPerSearchSecond: +(sum('simulations') / searchSeconds).toFixed(1),
    meanSearchMs: +(sum('searchMs') / Math.max(1, sum('searches'))).toFixed(2),
    workerCpuSeconds: +results.reduce((total, r) => total + r.cpuSeconds, 0).toFixed(1),
    machineCpuUtilization: +(busy / (busy + idle)).toFixed(3), logicalCpus: cpus().length,
    maxWorkerHeapMB: +Math.max(0, ...results.map(r => r.heapMB)).toFixed(1), memoryUsedGB: +((totalmem() - freemem()) / 2 ** 30).toFixed(2), memoryTotalGB: +(totalmem() / 2 ** 30).toFixed(2),
    networkCacheHits: results.reduce((total, r) => total + r.evaluator.cacheHits, 0), networkEvaluations: results.reduce((total, r) => total + r.evaluator.evaluations, 0),
    networkMs: +results.reduce((total, r) => total + r.evaluator.milliseconds, 0).toFixed(0),
  },
}
writeFileSync(join(values.output, 'summary.json'), `${JSON.stringify(summary, null, 2)}\n`)
writeFileSync(join(values.output, 'belief-prior.json'), `${JSON.stringify(finalizePrior(accumulator, `self-play ${values.output}`), null, 1)}\n`)
const shards = readdirSync(values.output).filter(name => name.endsWith('.wcrb')).length
console.log(JSON.stringify({ output: values.output, shards, games: summary.games, samples: summary.samples, outcomes, wins, averageTurns: +summary.averageTurns.toFixed(1), ...summary.performance }))
