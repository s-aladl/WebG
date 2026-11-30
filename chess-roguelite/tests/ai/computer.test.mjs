import test from 'node:test'
import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { Chess } from 'chess.js'
import { createSearchAgent } from '../../src/ai/alpha-beta/search.ts'
import { TRAINED_WEIGHTS } from '../../src/ai/alpha-beta/weights.ts'
import { searchWorld } from '../../src/ai/alpha-beta/world.ts'
import { COMPUTER_SEARCH } from '../../src/ai/computer/settings.ts'
import { decideComputerAction } from '../../src/ai/computer/turn.ts'
import { createAgent } from '../../src/ai/match.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { ARTIFACTS, artifactRoll } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'
import { createMatchSetup } from '../../src/session.ts'
import { HeadlessGame, observeGameState } from '../../src/simulation/environment.ts'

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

test('the Computer opponent is the alpha-beta AI at its evaluated 600-node budget, and the browser code never loads the network AI', () => {
  assert.deepEqual(COMPUTER_SEARCH, { weights: TRAINED_WEIGHTS, nodes: 600, timeMs: 1500 })
  const folder = new URL('../../src/ai/computer/', import.meta.url)
  for (const file of readdirSync(folder)) {
    const source = readFileSync(new URL(file, folder), 'utf8')
    assert.doesNotMatch(source, /from '\.\.\/network\/|\.wcnet/, `${file} must not import the network AI`)
  }
})

test('match setups hold the mode and cleaned player names only', () => {
  assert.deepEqual(createMatchSetup('computer', { w: '  Ana   Lee ', b: '' }), { mode: 'computer', players: { w: 'Ana Lee', b: 'Computer' } })
  assert.deepEqual(createMatchSetup('local', { w: '', b: '' }), { mode: 'local', players: { w: 'White Player', b: 'Black Player' } })
})

test('the browser observation path equals the headless private observation', () => {
  for (const state of playedStates('ai:browser-observation', 40)) for (const viewer of ['w', 'b']) {
    assert.deepEqual(observeGameState(state, viewer), observe(state, viewer))
  }
  assert.equal(searchWorld(observeGameState(createGameState('ai:world'), 'w')).seed.startsWith('search-world'), true)
})

test('computer turns see only the private observation, retry hidden rejections and never stall', async () => {
  const search = createSearchAgent({ nodes: 300 })
  const seen = []
  const chooser = async (observation, proposals) => { seen.push(observation); return search.choose(observation, proposals) }
  // Black to move can capture a hanging queen.
  const hanging = { ...scenario('7k/8/4p3/3Q4/8/8/8/7K b - - 0 1'), phase: 'move' }
  assert.deepEqual(await decideComputerAction(hanging, 'b', chooser), { type: 'move', from: 'e6', to: 'd5' })
  assert.deepEqual(seen[0], observeGameState(hanging, 'b'))
  assert.ok(!JSON.stringify(seen[0]).includes(hanging.seed), 'no seed reaches the chooser')
  // A hidden White Wall blocks the visible best capture: retried, then a legal action.
  const blocked = { ...scenario('Q6k/8/8/8/8/8/8/q6K b - - 0 1'), phase: 'move' }
  blocked.artifacts = { tiles: { a5: card('wall', 'w') }, pieces: {} }
  const ids = []
  const recording = async (observation, proposals) => { const id = search.choose(observation, proposals); ids.push(id); return id }
  const action = await decideComputerAction(blocked, 'b', recording)
  assert.equal(ids[0], 'v1:move:a1:a8:-')
  assert.notDeepEqual(action, { type: 'move', from: 'a1', to: 'a8' })
  assert.equal(dispatchGame(blocked, action).error, null)
  // A broken chooser still yields a legal action (Skip in the Artifact Phase).
  const opening = createGameState('ai:computer-fallback')
  assert.deepEqual(await decideComputerAction({ ...opening, chess: new Chess('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1') }, 'b', async () => 'v1:bogus'), { type: 'skip' })
  assert.equal(await decideComputerAction(opening, 'b', chooser), null, 'not the computer\'s turn')
})

test('a full Computer-mode game completes with the computer acting only through decideComputerAction', async () => {
  const computer = createSearchAgent({ nodes: 80 }), human = createAgent('heuristic', 'human')
  let state = createGameState('ai:computer-game')
  for (let step = 0; step < 400 && !gameStatus(state).over && state.completedMoves < 40; step++) {
    const player = state.chess.turn()
    const seat = player === 'b' ? computer : human
    const action = await decideComputerAction(state, player, async (observation, proposals) => seat.choose(observation, proposals))
    const result = dispatchGame(state, action)
    assert.equal(result.error, null, JSON.stringify(action))
    state = result.state
  }
  assert.ok(gameStatus(state).over || state.completedMoves >= 40)
})
