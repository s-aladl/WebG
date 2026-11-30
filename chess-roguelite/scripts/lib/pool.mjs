import { Worker } from 'node:worker_threads'
import { readFileSync } from 'node:fs'
import { parseWeights } from '../../src/ai/alpha-beta/weights.ts'
import { summarizePairs } from './elo.mjs'

/** Run seeded tasks on worker threads; results keep task order. Default 4 workers:
 * on the reference laptop (4 performance cores) more workers did not add throughput.
 * `onResult(result, index)` runs as each task finishes (e.g. to persist it at once). */
export async function runTasks(tasks, workers = 4, onProgress, onResult) {
  const results = new Array(tasks.length)
  if (!tasks.length) return results
  const url = new URL('./worker.mjs', import.meta.url)
  // Forward only what workers need; some parent flags (e.g. under the test runner) are invalid for workers.
  const execArgv = process.execArgv.filter(flag => flag === '--experimental-strip-types' || flag === '--no-warnings')
  const pool = Array.from({ length: Math.max(1, Math.min(workers, tasks.length)) }, () => new Worker(url, { execArgv }))
  let next = 0, done = 0
  try {
    await Promise.all(pool.map(worker => new Promise((resolve, reject) => {
      const give = () => { if (next >= tasks.length) { resolve(); return } const id = next++; worker.postMessage({ id, task: tasks[id] }) }
      worker.on('message', ({ id, result, error }) => {
        if (error) { reject(new Error(error)); return }
        try { onResult?.(result, id) } catch (failure) { reject(failure); return }
        results[id] = result
        onProgress?.(++done, tasks.length)
        give()
      })
      worker.on('error', reject)
      give()
    })))
  } finally {
    await Promise.all(pool.map(worker => worker.terminate()))
  }
  return results
}

export const loadWeights = path => path ? parseWeights(JSON.parse(readFileSync(path, 'utf8'))) : undefined

export function latencySummary(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const at = q => sorted.length ? +sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))].toFixed(1) : null
  return { decisions: sorted.length, meanMs: sorted.length ? +(sorted.reduce((a, b) => a + b, 0) / sorted.length).toFixed(1) : null, p50Ms: at(0.5), p95Ms: at(0.95), maxMs: at(1) }
}

export const progress = label => (done, total) => { if (done === total || done % Math.max(1, Math.floor(total / 10)) === 0) process.stderr.write(`${label}: ${done}/${total}\n`) }

/** Paired-colour match: each seed `${seed}:${pair}` is played with the focal agent as
 * White, then Black. Network agents take .wcnet paths (focalNetwork/opponentNetwork). */
export async function arena({ focal, focalWeights, focalNetwork, focalPrior, opponent, opponentWeights, opponentNetwork, opponentPrior,
  pairs, pairOffset = 0, seed, workers = 4, maxTurns = 120, maxActions = 600, label = 'arena' }) {
  const tasks = []
  for (let pair = pairOffset; pair < pairOffset + pairs; pair++) for (const focalColour of ['w', 'b']) {
    tasks.push({ type: 'match', pair, focalColour, seed: `${seed}:${pair}`, focal, focalWeights, focalNetwork, focalPrior,
      opponent, opponentWeights, opponentNetwork, opponentPrior, maxTurns, maxActions })
  }
  const started = performance.now()
  const games = await runTasks(tasks, workers, progress(label))
  const records = games.map(game => ({ pair: game.pair, focalColour: game.focalColour, turns: game.turns, reason: game.result.reason,
    score: game.result.terminated ? game.result.winner === game.focalColour ? 1 : game.result.winner ? 0 : 0.5 : null }))
  const search = side => {
    const stats = games.map(game => game.search?.[side]).filter(Boolean)
    if (!stats.length) return null
    const total = key => stats.reduce((sum, s) => sum + s[key], 0)
    return { searches: total('searches'), simulations: total('simulations'), nodes: total('nodes'), meanSearchMs: +(total('milliseconds') / Math.max(1, total('searches'))).toFixed(2),
      simulationsPerSecond: +(total('simulations') / Math.max(1e-9, total('milliseconds') / 1000)).toFixed(1), averageDepth: +(total('depthTotal') / Math.max(1, total('simulations'))).toFixed(2) }
  }
  return { focal, opponent, focalNetwork: focalNetwork ?? null, opponentNetwork: opponentNetwork ?? null, seed, pairs, pairOffset, maxTurns, maxActions, ...summarizePairs(records, `${seed}:bootstrap`),
    invalidActions: games.reduce((sum, game) => sum + game.invalidActions, 0),
    latency: { focal: latencySummary(games.flatMap(game => game.latency.focal)), opponent: latencySummary(games.flatMap(game => game.latency.opponent)) },
    search: { focal: search('focal'), opponent: search('opponent') },
    seconds: +((performance.now() - started) / 1000).toFixed(1), records }
}
