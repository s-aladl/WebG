import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { features, FEATURES, FEATURE_VERSION } from '../../src/ai/alpha-beta/features.ts'
import { createAgent, playMatch } from '../../src/ai/match.ts'
import { createSearchAgent } from '../../src/ai/alpha-beta/search.ts'
import { DEFAULT_WEIGHTS, parseWeights, toWeightsFile } from '../../src/ai/alpha-beta/weights.ts'
import { searchWorld } from '../../src/ai/alpha-beta/world.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { ARTIFACTS, artifactRoll } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

const card = (id, owner, attachedAt = 0) => ({ id: `ai:${owner}:${id}`, owner, attachedAt, definition: ARTIFACTS.find(a => a.id === id) })
function scenario(fen, hand = [], seed = 'ai-scenario') {
  const state = createGameState(seed)
  state.chess = new Chess(fen)
  const turn = state.chess.turn()
  state.completedMoves = turn === 'w' ? 0 : 1
  state.round = readRound(state.chess, state.completedMoves)
  state.hands = { w: [], b: [] }
  state.hands[turn] = hand.map(id => card(id, turn))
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
    state = dispatchGame(state, pool[Math.floor(artifactRoll(`${seed}:pick:${index}`) * pool.length)].action).state
  }
}

test('evaluation features are antisymmetric between players, so negamax is consistent', () => {
  let checked = 0
  for (const state of playedStates('ai:antisymmetry', 90)) {
    const white = features(state, 'w'), black = features(state, 'b')
    white.forEach((value, index) => assert.ok(Math.abs(value + black[index]) < 1e-9, `${FEATURES[index]} at ${state.chess.fen()}`))
    checked++
  }
  assert.ok(checked > 60)
})

test('evaluation features of the search world come only from the private view: opponent hand and hidden effects do not change them', () => {
  const observationFeatures = observation => Array.from(features(searchWorld(observation), observation.viewer))
  for (const state of playedStates('ai:feature-privacy', 50)) {
    const viewer = state.chess.turn(), enemy = viewer === 'w' ? 'b' : 'w'
    const base = observationFeatures(observe(state, viewer))
    const altered = { ...state, hands: { ...state.hands, [enemy]: ['bomb', 'mimic', 'hunger'].slice(0, state.hands[enemy].length).map(id => card(id, enemy)) },
      artifacts: { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } } }
    const empty = ['a3', 'h3', 'a6', 'h6'].find(square => !altered.chess.get(square) && !altered.artifacts.tiles[square])
    if (empty) altered.artifacts.tiles[empty] = card('mine', enemy)
    assert.deepEqual(observationFeatures(observe(altered, viewer)), base)
  }
})

test('weights checkpoints round-trip and reject incompatible or invalid files', () => {
  assert.deepEqual(parseWeights(JSON.parse(JSON.stringify(toWeightsFile(DEFAULT_WEIGHTS, { generation: 3 })))), DEFAULT_WEIGHTS)
  const file = toWeightsFile(DEFAULT_WEIGHTS)
  assert.throws(() => parseWeights({ ...file, featureVersion: FEATURE_VERSION + 1 }), /incompatible/)
  assert.throws(() => parseWeights({ ...file, features: [...FEATURES].reverse() }), /incompatible/)
  assert.throws(() => parseWeights({ ...file, weights: { ...file.weights, queen: Infinity } }), /finite/)
  assert.throws(() => parseWeights({ ...file, format: 'other' }), /Not a/)
})

test('search finds checkmate, wins hanging material and is deterministic', () => {
  const game = new HeadlessGame({ initialState: { ...scenario('7k/8/5KQ1/8/8/8/8/8 w - - 0 1'), phase: 'move' } })
  const observation = game.observe('w')
  assert.equal(createSearchAgent({ nodes: 400 }).choose(observation), 'v1:move:g6:g7:-')
  const hanging = new HeadlessGame({ initialState: { ...scenario('7k/8/8/3q4/4P3/8/8/K7 w - - 0 1'), phase: 'move' } }).observe('w')
  const first = createSearchAgent({ nodes: 400 }).choose(hanging)
  assert.equal(first, 'v1:move:e4:d5:-')
  assert.equal(createSearchAgent({ nodes: 400 }).choose(hanging), first)
})

test('search only chooses visible proposals, honours rejections and stays within its node budget', () => {
  const observation = new HeadlessGame({ initialState: { ...scenario('7k/8/8/3q4/4P3/8/8/K7 w - - 0 1'), phase: 'move' } }).observe('w')
  const agent = createSearchAgent({ nodes: 300 })
  const remaining = observation.actionCandidates.filter(action => action.id !== 'v1:move:e4:d5:-')
  const choice = agent.choose(observation, remaining)
  assert.ok(remaining.some(action => action.id === choice))
  assert.equal(agent.choose(observation, []), null)
  assert.equal(agent.choose(observation, [{ id: 'v1:move:a1:h8:-', kind: 'move', from: 'a1', to: 'h8' }]), null, 'never invents proposals')
  assert.ok(agent.statistics.nodes <= 2 * (300 + 1))
})

test('artifact decisions return a legal visible action and weigh every Gamble outcome', () => {
  // Winning K+R vs K: Gamble deletes the rook 70% of the time (an immediate draw), so never gamble it.
  const state = scenario('7k/8/8/8/8/8/8/KR6 w - - 0 1', ['gamble'])
  const observation = observe(state)
  const choice = createSearchAgent({ nodes: 800 }).choose(observation)
  assert.ok(observation.actionCandidates.some(action => action.id === choice))
  assert.notEqual(choice, 'v1:play:0:b1')
  assert.ok(observation.actionCandidates.some(action => action.id === 'v1:play:0:b1'), 'Gamble on the rook was available')
  // Opening Artifact Phase with a real hand: a legal visible action every time.
  const opening = new HeadlessGame({ seed: 'ai:opening' }).observe('w')
  const openingChoice = createSearchAgent({ nodes: 600 }).choose(opening)
  assert.ok(opening.actionCandidates.some(action => action.id === openingChoice))
})

test('agent specs validate options and matches report private-play latency', () => {
  assert.throws(() => createAgent('search:speed=9', 's'), /Unknown option/)
  assert.throws(() => createAgent('oracle', 's'), /Unknown agent/)
  assert.equal(createAgent('search:nodes=50,depth=2', 's').settings.nodes, 50)
  const outcome = playMatch({ seed: 'ai:match', agents: { w: createAgent('search:nodes=60', 'w'), b: createAgent('random', 'b') }, maxTurns: 6, maxActions: 60 })
  assert.equal(outcome.result.terminal, true)
  assert.ok(outcome.latency.w.length > 0 && outcome.latency.b.length > 0)
  const again = playMatch({ seed: 'ai:match', agents: { w: createAgent('search:nodes=60', 'w'), b: createAgent('random', 'b') }, maxTurns: 6, maxActions: 60 })
  assert.deepEqual(again.result, outcome.result)
  assert.equal(again.actions, outcome.actions)
})

test('matches stay bounded when a seat never proposes a valid action', () => {
  const broken = { name: 'broken', choose: () => 'v1:not-an-action' }
  const outcome = playMatch({ seed: 'ai:broken-seat', agents: { w: broken, b: createAgent('random', 'b') }, maxTurns: 20, maxActions: 30 })
  assert.equal(outcome.result.truncated, true)
  assert.equal(outcome.result.reason, 'max-actions')
  assert.deepEqual(outcome.result.rewards, { w: 0, b: 0 })
  assert.equal(outcome.invalidActions, 30)
})
