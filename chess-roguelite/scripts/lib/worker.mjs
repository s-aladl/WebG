// Worker thread for arena, self-play and belief-prior games. Each task is self-contained
// and seeded, so results do not depend on which worker runs it or in what order. Network
// and belief-prior files are loaded once per worker and cached.
import { parentPort } from 'node:worker_threads'
import { readFileSync } from 'node:fs'
import { createAgent, playMatch } from '../../src/ai/match.ts'
import { PolicyValueNetwork } from '../../src/ai/network/inference.ts'
import { networkEvaluator } from '../../src/ai/network/mcts/evaluator.ts'
import { accumulate, emptyAccumulator, parsePrior } from '../../src/ai/network/mcts/beliefPrior.ts'
import { playSelfPlayGame, playTeacherGame } from '../../src/ai/network/selfplay.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

const other = colour => colour === 'w' ? 'b' : 'w'
const networks = new Map(), priors = new Map()
const network = path => {
  if (!path) return undefined
  if (!networks.has(path)) networks.set(path, new PolicyValueNetwork(readFileSync(path)))
  return networks.get(path)
}
const prior = path => {
  if (!path) return null
  if (!priors.has(path)) priors.set(path, parsePrior(JSON.parse(readFileSync(path, 'utf8'))))
  return priors.get(path)
}
const searchStatistics = agent => agent.statistics && 'searches' in agent.statistics ? { ...agent.statistics } : null

function run(task) {
  const caps = { maxTurns: task.maxTurns, maxActions: task.maxActions }
  if (task.type === 'match') {
    const focal = task.focalColour, opponent = other(focal)
    const agents = {
      [focal]: createAgent(task.focal, `${task.seed}:focal`, task.focalWeights, { network: network(task.focalNetwork), prior: prior(task.focalPrior) }),
      [opponent]: createAgent(task.opponent, `${task.seed}:opponent`, task.opponentWeights, { network: network(task.opponentNetwork), prior: prior(task.opponentPrior) }),
    }
    const outcome = playMatch({ seed: task.seed, agents, ...caps })
    return { pair: task.pair, focalColour: focal, result: outcome.result, turns: outcome.completedTurns, invalidActions: outcome.invalidActions,
      latency: { focal: outcome.latency[focal], opponent: outcome.latency[opponent] },
      search: { focal: searchStatistics(agents[focal]), opponent: searchStatistics(agents[opponent]) } }
  }
  if (task.type === 'selfplay') {
    const evaluator = networkEvaluator(network(task.network))
    const accumulator = emptyAccumulator()
    // Per-thread CPU time (process.cpuUsage would count every worker in the process).
    const threadCpu = () => (process.threadCpuUsage ?? process.cpuUsage)()
    const started = performance.now(), cpu = threadCpu()
    const games = task.seeds.map(seed => playSelfPlayGame({ seed, evaluator, settings: task.settings, prior: prior(task.prior), priorAccumulator: accumulator }))
    const end = threadCpu(), used = { user: end.user - cpu.user, system: end.system - cpu.system }
    return { games, accumulator, seconds: (performance.now() - started) / 1000, cpuSeconds: (used.user + used.system) / 1e6,
      evaluator: { ...evaluator.statistics }, heapMB: process.memoryUsage().heapUsed / 2 ** 20 }
  }
  if (task.type === 'teacher') {
    // Supervised-distillation data: the teacher agent plays both seats.
    const started = performance.now()
    const games = task.seeds.map(seed => playTeacherGame({ seed, randomTurns: task.randomTurns, maxTurns: task.maxTurns, maxActions: task.maxActions,
      teacher: { w: createAgent(task.teacher, `${seed}:w`), b: createAgent(task.teacher, `${seed}:b`) } }))
    return { games, accumulator: emptyAccumulator(), seconds: (performance.now() - started) / 1000, cpuSeconds: 0, evaluator: { evaluations: 0, cacheHits: 0, milliseconds: 0 }, heapMB: process.memoryUsage().heapUsed / 2 ** 20 }
  }
  if (task.type === 'belief') {
    // Administrative logging: the referee counts hidden opponent artifacts at each decision.
    const accumulator = emptyAccumulator()
    const agents = { w: createAgent(task.agent, `${task.seed}:w`, undefined, { network: network(task.network) }), b: createAgent(task.agent, `${task.seed}:b`, undefined, { network: network(task.network) }) }
    const game = new HeadlessGame({ seed: task.seed, ...caps })
    let rejected = new Set()
    while (!game.result().terminal) {
      const player = game.currentPlayer(), observation = game.observe(player)
      accumulate(accumulator, game.adminState(), player)
      const choice = agents[player].choose(observation, observation.actionCandidates.filter(action => !rejected.has(action.id))) ?? 'v1:skip'
      const step = game.step(choice, player)
      if (step.accepted) rejected = new Set(); else rejected.add(choice)
    }
    return { accumulator, turns: game.statistics().completedTurns }
  }
  throw new Error(`Unknown task type ${task.type}`)
}

parentPort.on('message', ({ id, task }) => {
  try { parentPort.postMessage({ id, result: run(task) }) } catch (error) { parentPort.postMessage({ id, error: error?.stack ?? String(error) }) }
})
