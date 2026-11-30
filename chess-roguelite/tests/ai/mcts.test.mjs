import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { createMctsAgent, parseMctsOptions } from '../../src/ai/network/mcts/agent.ts'
import { accumulate, emptyAccumulator, finalizePrior, parsePrior } from '../../src/ai/network/mcts/beliefPrior.ts'
import { HIDDEN_TYPES, sampleWorld } from '../../src/ai/network/mcts/determinize.ts'
import { uniformEvaluator } from '../../src/ai/network/mcts/evaluator.ts'
import { bestIndex, DEFAULT_MCTS, searchObservation, visitPolicy } from '../../src/ai/network/mcts/ismcts.ts'
import { dirichlet, seededRandom } from '../../src/ai/network/mcts/random.ts'
import { DEFAULT_SELF_PLAY, playSelfPlayGame } from '../../src/ai/network/selfplay.ts'
import { COMPACT_ACTION_BYTES, compactAction } from '../../src/ai/network/encoding.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { ARTIFACTS, artifactRoll } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { gambleOutcome, gambleRolls } from '../../src/game/gamble.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'
import { HeadlessGame, observeGameState } from '../../src/simulation/environment.ts'
import priorFile from '../../models/belief-prior.json' with { type: 'json' }

const prior = parsePrior(priorFile)
const card = (id, owner, attachedAt = 0) => ({ id: `mcts:${owner}:${id}`, owner, attachedAt, definition: ARTIFACTS.find(a => a.id === id) })
function scenario(fen, hand = [], seed = 'mcts-scenario', phase = 'artifact') {
  const state = createGameState(seed)
  state.chess = new Chess(fen)
  const turn = state.chess.turn()
  state.completedMoves = turn === 'w' ? 0 : 1
  state.round = readRound(state.chess, state.completedMoves)
  state.hands = { w: [], b: [] }
  state.hands[turn] = hand.map(id => card(id, turn))
  state.phase = phase
  state.positions = [gamePositionKey(state)]
  return state
}
const observe = (state, viewer = state.chess.turn()) => new HeadlessGame({ initialState: state, seed: state.seed }).observe(viewer)
function* playedStates(seed, limit) {
  let state = createGameState(seed)
  for (let index = 0; index < limit && !gameStatus(state).over; index++) {
    yield state
    const entries = actionCatalogue(state)
    const plays = entries.filter(entry => entry.option.kind === 'play')
    const pool = plays.length && artifactRoll(`${seed}:mode:${index}`) < 0.6 ? plays : entries
    state = { ...dispatchGame(state, pool[Math.floor(artifactRoll(`${seed}:pick:${index}`) * pool.length)].action).state, previous: undefined }
  }
}
// A transparent test evaluator: uniform priors and a material value for the actor.
const MATERIAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 }
function materialEvaluator() {
  const statistics = { evaluations: 0, cacheHits: 0, milliseconds: 0 }
  return { name: 'material', statistics, evaluate(observation, options) {
    statistics.evaluations++
    const balance = observation.board.reduce((sum, piece) => sum + MATERIAL[piece.type] * (piece.color === observation.viewer ? 1 : -1), 0)
    return { priors: new Float64Array(options.length).fill(1 / options.length), value: Math.tanh(balance / 6) }
  } }
}
// Flat test evaluators give every position the same value, so first-play-urgency
// reduction (meant for informative networks) would keep revisiting one move: use 0.
const search = (observation, settings = {}, evaluator = uniformEvaluator(), seed = 'mcts-test') =>
  searchObservation(observation, observation.actionCandidates, evaluator, { ...DEFAULT_MCTS, fpuReduction: 0, ...settings }, { random: seededRandom(seed), seed, prior })

test('MCTS finds mate in one and captures a hanging queen through engine transitions', () => {
  const mate = observe(scenario('7k/8/5KQ1/8/8/8/8/8 w - - 0 1', [], 'mcts:mate', 'move'))
  const result = search(mate, { simulations: 200, belief: 'none', worlds: 1 })
  assert.equal(result.options[bestIndex(result)].id, 'v1:move:g6:g7:-')
  assert.ok(result.q[bestIndex(result)] > 0.99, 'a forced win is worth +1 to the mover')
  const hanging = observe(scenario('7k/8/8/3q4/4P3/8/8/K7 w - - 0 1', [], 'mcts:hanging', 'move'))
  const capture = search(hanging, { simulations: 200, belief: 'none', worlds: 1 }, materialEvaluator())
  assert.equal(capture.options[bestIndex(capture)].id, 'v1:move:e4:d5:-')
})

test('the value perspective flips only when control changes player', () => {
  // Artifact Phase with a mate in one: Skip keeps White to move, so it must be worth +1 to White.
  const observation = observe(scenario('7k/8/5KQ1/8/8/8/8/8 w - - 0 1', ['castle-seal'], 'mcts:phase-perspective'))
  const result = search(observation, { simulations: 300, belief: 'none', worlds: 1 })
  const skip = result.options.findIndex(option => option.id === 'v1:skip')
  assert.equal(result.options.length, 2)
  // Averages include non-mating lines (worth 0 to this flat evaluator); a sign error at the
  // Artifact->Move transition would make this about -0.6 instead.
  assert.ok(result.q[skip] > 0.4, `Q(skip) = ${result.q[skip]}`)
  // A checking card ends the turn: Phase on a1 checks along the a-file through White's own pawn,
  // and Black (no cards in this world) has no reply, so the card itself is worth +1 to White.
  const start = scenario('kr6/1p6/8/8/8/8/P7/R6K w - - 0 1', ['phase'], 'mcts:checking-card')
  // Black really holds three cards that cannot help; White sees only that there are three.
  start.hands.b = ['wall', 'mine', 'bomb'].map(id => card(id, 'b'))
  const phase = observe(start)
  const checking = search(phase, { simulations: 200, belief: 'none', worlds: 1 })
  const play = checking.options.findIndex(option => option.id === 'v1:play:0:a1')
  assert.ok(play >= 0, 'Phase on the rook is a visible proposal')
  assert.equal(checking.options[bestIndex(checking)].id, 'v1:play:0:a1')
  assert.ok(checking.q[play] > 0.99, `Q(phase) = ${checking.q[play]}`)
  // With sampled opponent hands, some worlds give Black a Clear that removes Phase: not a sure win.
  const uncertain = search(phase, { simulations: 400, belief: 'hand', worlds: 16 })
  assert.ok(uncertain.q[play] < checking.q[play], 'hidden opponent cards lower a card mate\'s certainty')
})

test('decisions depend only on the private observation: hidden enemy cards, effects and the seed never leak', () => {
  for (const state of playedStates('mcts:isolation', 40)) {
    if (state.completedMoves % 3) continue
    const viewer = state.chess.turn(), enemy = viewer === 'w' ? 'b' : 'w'
    const altered = { ...state, seed: `${state.seed}:other`, hands: { ...state.hands, [enemy]: ['bomb', 'mimic', 'hunger'].slice(0, state.hands[enemy].length).map(id => card(id, enemy)) },
      artifacts: { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } } }
    const empty = ['a3', 'h3', 'a6', 'h6'].find(square => !altered.chess.get(square) && !altered.artifacts.tiles[square])
    if (empty) altered.artifacts.tiles[empty] = card('mine', enemy)
    const a = observeGameState(state, viewer), b = observeGameState(altered, viewer)
    assert.deepEqual(b, a, 'identical observations')
    const agent = seed => createMctsAgent({ evaluator: uniformEvaluator(), settings: { simulations: 48, worlds: 4, belief: 'full' }, prior, seed })
    const first = agent('iso'), second = agent('iso')
    assert.equal(second.choose(b), first.choose(a))
    assert.deepEqual(Array.from(second.lastSearch?.visits ?? []), Array.from(first.lastSearch?.visits ?? []))
  }
})

test('sampled worlds are valid hypothetical states: the observer sees exactly its observation', () => {
  let worlds = 0, hiddenPlaced = 0
  for (const state of playedStates('mcts:worlds', 70)) {
    const viewer = state.chess.turn(), observation = observeGameState(state, viewer)
    for (const belief of ['none', 'hand', 'full']) for (let k = 0; k < 3; k++) {
      const world = sampleWorld(observation, { belief, prior, random: seededRandom(`w:${worlds}`), seed: `world:${worlds}` })
      worlds++
      const seen = observeGameState(world, viewer)
      assert.deepEqual(seen, observation, `belief ${belief} world must reproduce the observation`)
      assert.equal(world.hands[viewer === 'w' ? 'b' : 'w'].length, observation.opponentHandCount)
      assert.notEqual(world.seed, state.seed, 'worlds never reuse the game seed')
      const enemy = viewer === 'w' ? 'b' : 'w'
      for (const category of ['tiles', 'pieces']) for (const item of Object.values(world.artifacts[category])) if (item.owner === enemy) {
        hiddenPlaced++
        assert.ok(HIDDEN_TYPES.includes(item.definition.id))
      }
      const definitions = world.hands[enemy].map(c => c.definition.id)
      assert.equal(new Set(definitions).size, definitions.length, 'sampled hands hold distinct cards')
    }
  }
  assert.ok(hiddenPlaced > 50, `full belief places hidden artifacts (${hiddenPlaced})`)
})

test('Gamble is a chance node at the published odds', () => {
  for (const piece of ['p', 'n', 'b', 'r']) {
    const outcomes = gambleRolls(piece)
    assert.ok(Math.abs(outcomes.reduce((sum, o) => sum + o.probability, 0) - 1) < 1e-12)
    // Each representative roll's probability is the measure of rolls giving the same outcome.
    const grid = 100000, mass = new Map()
    for (let i = 0; i < grid; i++) { const outcome = gambleOutcome(piece, (i + 0.5) / grid); mass.set(outcome, (mass.get(outcome) ?? 0) + 1 / grid) }
    for (const { roll, probability } of outcomes) assert.ok(Math.abs(mass.get(gambleOutcome(piece, roll)) - probability) < 1e-4, `${piece} ${roll}`)
    assert.equal(new Set(outcomes.map(o => gambleOutcome(piece, o.roll))).size, outcomes.length)
  }
  // K+R vs K: gambling the rook (70% deletion -> a dead draw) must not be preferred over keeping it.
  const observation = observe(scenario('7k/8/8/8/8/8/8/KR6 w - - 0 1', ['gamble']))
  const result = search(observation, { simulations: 300, belief: 'none', worlds: 1 }, materialEvaluator())
  const gamble = result.options.findIndex(option => option.id === 'v1:play:0:b1')
  const skip = result.options.findIndex(option => option.id === 'v1:skip')
  assert.ok(gamble >= 0 && result.q[gamble] < result.q[skip], `Q(gamble) ${result.q[gamble]} vs Q(skip) ${result.q[skip]}`)
})

test('search is legal and reproducible: visible proposals only, rejections honoured, fixed seeds repeat', () => {
  const observation = observe(scenario('7k/8/8/3q4/4P3/8/8/K7 w - - 0 1', [], 'mcts:legal', 'move'))
  const agent = createMctsAgent({ evaluator: uniformEvaluator(), settings: { simulations: 64, worlds: 2 }, seed: 'legal' })
  const remaining = observation.actionCandidates.filter(action => action.id !== 'v1:move:e4:d5:-')
  assert.ok(remaining.some(action => action.id === agent.choose(observation, remaining)))
  assert.equal(agent.choose(observation, []), null)
  assert.equal(agent.choose(observation, [{ id: 'v1:move:a1:h8:-', kind: 'move', from: 'a1', to: 'h8' }]), null, 'never invents proposals')
  const opening = new HeadlessGame({ seed: 'mcts:repro' }).observe('w')
  const a = search(opening, { simulations: 64, worlds: 4, belief: 'full' }, uniformEvaluator(), 'same')
  const b = search(opening, { simulations: 64, worlds: 4, belief: 'full' }, uniformEvaluator(), 'same')
  assert.deepEqual(Array.from(a.visits), Array.from(b.visits))
  assert.equal(a.statistics.simulations, 64)
  const pimc = search(opening, { simulations: 64, worlds: 4, belief: 'hand', mode: 'pimc' })
  assert.equal(pimc.visits.reduce((sum, v) => sum + v, 0), 64, 'PIMC sums root visits over its worlds')
  assert.throws(() => parseMctsOptions('sims=10,speed=2'), /Unknown MCTS option/)
  assert.throws(() => search(opening, { simulations: 0 }), /simulations/)
})

test('visit policies are normalized distributions over the root proposals', () => {
  const observation = new HeadlessGame({ seed: 'mcts:policy' }).observe('w')
  const result = search(observation, { simulations: 80, worlds: 2, belief: 'hand', dirichletEpsilon: 0.25 })
  for (const temperature of [1, 0.5, 0]) {
    const policy = visitPolicy(result, temperature)
    assert.equal(policy.length, result.options.length)
    assert.ok(Math.abs(policy.reduce((sum, p) => sum + p, 0) - 1) < 1e-9)
    policy.forEach((p, i) => { if (result.visits[i] === 0) assert.equal(p, 0) })
  }
  assert.ok(Math.abs(result.priors.reduce((sum, p) => sum + p, 0) - 1) < 1e-9, 'noisy priors stay normalized')
  const noise = dirichlet(0.3, 20, seededRandom('d'))
  assert.ok(Math.abs(noise.reduce((sum, p) => sum + p, 0) - 1) < 1e-12 && noise.every(p => p >= 0))
})

test('self-play assigns terminal outcomes to each player\'s decisions and records valid samples', () => {
  const settings = { ...DEFAULT_SELF_PLAY, search: { ...DEFAULT_SELF_PLAY.search, simulations: 48, worlds: 1, belief: 'none' }, temperatureTurns: 0 }
  // White to move mates; both players' searched decisions are recorded before the end.
  const start = scenario('7k/8/5KQ1/8/8/8/8/8 w - - 0 1', ['wall'], 'mcts:selfplay')
  const game = playSelfPlayGame({ seed: 'mcts:selfplay', evaluator: uniformEvaluator(), settings, initialState: start })
  assert.equal(game.result.winner, 'w')
  assert.ok(game.samples.length > 0)
  for (const sample of game.samples) {
    assert.equal(sample.value, sample.player === 'w' ? 1 : -1)
    assert.equal(sample.actions.length, sample.policy.length * COMPACT_ACTION_BYTES)
    assert.ok(Math.abs(sample.policy.reduce((sum, p) => sum + p, 0) - 1) < 1e-6)
    assert.equal(sample.indices.length, sample.values.length)
  }
  // Reproducible: the same seed replays the same game and samples.
  const again = playSelfPlayGame({ seed: 'mcts:selfplay', evaluator: uniformEvaluator(), settings, initialState: start })
  assert.deepEqual(again.samples.map(s => Array.from(s.policy)), game.samples.map(s => Array.from(s.policy)))
  // A full self-play game from the standard start terminates and labels draws/caps as 0.
  const capped = playSelfPlayGame({ seed: 'mcts:capped', evaluator: uniformEvaluator(), settings: { ...settings, maxTurns: 6, maxActions: 60 } })
  assert.equal(capped.result.terminal, true)
  for (const sample of capped.samples) assert.equal(sample.value, capped.result.winner ? (capped.result.winner === sample.player ? 1 : -1) : 0)
  assert.equal(compactAction({ id: 'v1:skip', kind: 'skip' }, 'w').length, COMPACT_ACTION_BYTES)
})

test('belief priors accumulate administrative counts and validate', () => {
  const accumulator = emptyAccumulator()
  for (const state of playedStates('mcts:prior', 40)) accumulate(accumulator, state, state.chess.turn())
  const fitted = finalizePrior(accumulator, 'test')
  assert.deepEqual(parsePrior(JSON.parse(JSON.stringify(fitted))), fitted)
  assert.throws(() => parsePrior({ ...fitted, lambda: { ...fitted.lambda, mine: [[1]] } }), /invalid/)
})
