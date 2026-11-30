// Supervised-distillation data: a teacher agent (default: the alpha-beta AI) plays itself
// from private observations; each decision records a one-hot target on the teacher's
// choice and the game outcome, in the replay-shard format the trainer reads.
//
//   node --experimental-strip-types scripts/training/teacher.mjs --games 300 --output training-runs/distill/teacher-ab600
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { progress, runTasks } from '../lib/pool.mjs'
import { writeShard } from '../lib/replay.mjs'

const { values } = parseArgs({ options: {
  teacher: { type: 'string', default: 'search:nodes=600' }, games: { type: 'string', default: '300' }, 'games-per-task': { type: 'string', default: '4' },
  'random-turns': { type: 'string', default: '4' }, workers: { type: 'string', default: '10' }, seed: { type: 'string', default: 'teacher' },
  'max-turns': { type: 'string', default: '200' }, output: { type: 'string' },
} })
if (!values.output) { console.log('Required: --output DIR'); process.exit(1) }
const games = Number(values.games), perTask = Number(values['games-per-task']), maxTurns = Number(values['max-turns'])
mkdirSync(values.output, { recursive: true })
const shard = index => join(values.output, `shard-${String(index).padStart(4, '0')}.wcrb`)
const tasks = []
for (let start = 0, index = 0; start < games; start += perTask, index++) {
  if (existsSync(shard(index))) continue
  tasks.push({ index, task: { type: 'teacher', teacher: values.teacher, randomTurns: Number(values['random-turns']), maxTurns, maxActions: maxTurns * 6,
    seeds: Array.from({ length: Math.min(perTask, games - start) }, (_, k) => `${values.seed}:${start + k}`) } })
}
const started = performance.now()
let samples = 0, finished = 0
const outcomes = {}
await runTasks(tasks.map(entry => entry.task), Number(values.workers), progress('teacher tasks'), (result, id) => {
  writeShard(shard(tasks[id].index), result.games, { teacher: values.teacher, seeds: tasks[id].task.seeds })
  for (const game of result.games) { samples += game.samples.length; finished++; outcomes[game.result.reason] = (outcomes[game.result.reason] ?? 0) + 1 }
})
const summary = { teacher: values.teacher, games: finished, samples, outcomes, seconds: +((performance.now() - started) / 1000).toFixed(1) }
writeFileSync(join(values.output, 'summary.json'), `${JSON.stringify(summary, null, 2)}\n`)
console.log(JSON.stringify(summary))
