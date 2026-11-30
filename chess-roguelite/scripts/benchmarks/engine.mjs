// Bounded, reproducible simulation benchmark. It measures throughput and prints a
// behaviour fingerprint (SHA-256 over every accepted action, rejection count and
// result) so optimizations can be proven to preserve gameplay exactly.
//
//   npm run benchmark -- --games 20 [--policy heuristic]
// The 20-game random fingerprint is acb83f452a4514a9 for the current rules.
import { createHash } from 'node:crypto'
import { parseArgs } from 'node:util'
import { HeadlessGame } from '../../src/simulation/environment.ts'
import { createHeuristicAgent, createRandomAgent } from '../../src/simulation/agents.ts'

const { values } = parseArgs({ options: {
  games: { type: 'string', default: '20' }, seed: { type: 'string', default: 'benchmark' },
  policy: { type: 'string', default: 'random' }, 'max-turns': { type: 'string', default: '120' },
  'max-actions': { type: 'string', default: '600' }, help: { type: 'boolean', default: false },
} })
if (values.help) {
  console.log('Options: --games N --seed S --policy random|heuristic --max-turns N --max-actions N')
  process.exit(0)
}
const games = Number(values.games), maxTurns = Number(values['max-turns']), maxActions = Number(values['max-actions'])
const makeAgent = (seed) => values.policy === 'heuristic' ? createHeuristicAgent(seed) : createRandomAgent(seed)

// In-process: private observations and visible candidates minus observed
// rejections, exactly the information a training policy receives.
function inProcess() {
  const hash = createHash('sha256')
  const timing = { observe: 0, choose: 0, step: 0 }
  let actions = 0, rejected = 0, turns = 0
  const outcomes = {}
  const started = performance.now()
  for (let index = 0; index < games; index++) {
    const seed = `${values.seed}:${index}`
    const game = new HeadlessGame({ seed, maxTurns, maxActions })
    const agents = { w: makeAgent(`${seed}:w`), b: makeAgent(`${seed}:b`) }
    let excluded = new Set()
    while (!game.result().terminal) {
      const player = game.currentPlayer()
      let tick = performance.now()
      const observation = game.observe(player)
      timing.observe += performance.now() - tick
      tick = performance.now()
      const choice = agents[player].choose(observation, observation.actionCandidates.filter(action => !excluded.has(action.id)))
      timing.choose += performance.now() - tick
      tick = performance.now()
      const step = game.step(choice ?? 'v1:skip', player)
      timing.step += performance.now() - tick
      actions++
      if (step.accepted) excluded = new Set()
      else { rejected++; excluded.add(choice) }
    }
    const result = game.result()
    turns += game.statistics().completedTurns
    outcomes[result.reason] = (outcomes[result.reason] ?? 0) + 1
    hash.update(JSON.stringify([seed, game.history().map(record => [record.action.id, record.fen]), game.statistics().invalidActions, result]))
  }
  const seconds = (performance.now() - started) / 1000
  return { mode: 'in-process', policy: values.policy, games, actions, rejected, completedTurns: turns, outcomes,
    seconds: +seconds.toFixed(2), actionsPerSecond: +(actions / seconds).toFixed(1), gamesPerSecond: +(games / seconds).toFixed(3),
    msPerAction: Object.fromEntries(Object.entries(timing).map(([key, value]) => [key, +(value / actions).toFixed(3)])),
    heapMB: +(process.memoryUsage().heapUsed / 2 ** 20).toFixed(1), rssMB: +(process.memoryUsage().rss / 2 ** 20).toFixed(1),
    fingerprint: hash.digest('hex').slice(0, 16) }
}

console.log(JSON.stringify(inProcess(), null, 2))
