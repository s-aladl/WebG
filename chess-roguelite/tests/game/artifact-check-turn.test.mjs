import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { ARTIFACTS, artifactRoll } from '../../src/game/artifacts.ts'
import { candidateMoves, gamePositionKey, safeFor } from '../../src/game/artifactRules.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { createGameState, dispatchGame, gameStatus, readRound, undoGame } from '../../src/game/state.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

const card = (id, owner = 'w', attachedAt = -1) => ({ id: `check-turn:${owner}:${id}`, owner, attachedAt, definition: ARTIFACTS.find(item => item.id === id) })
function setup(fen, completedMoves = 0) {
  const state = createGameState('check-turn')
  state.chess = new Chess(fen)
  state.completedMoves = completedMoves
  state.round = readRound(state.chess, completedMoves)
  state.hands = { w: [card('phase'), card('phoenix-mark'), card('gamble')], b: [card('phase', 'b'), card('mine', 'b'), card('gamble', 'b')] }
  state.positions = [gamePositionKey(state)]
  return state
}
function play(state, id, square) {
  const player = state.chess.turn()
  const result = dispatchGame(state, { type: 'place', player, cardId: state.hands[player].find(item => item.definition.id === id).id, square })
  assert.equal(result.error, null)
  return result.state
}
function checkingPhase(player) {
  return player === 'w' ? setup('k7/8/8/8/8/8/P7/R6K w - - 0 1') : setup('r6k/p7/8/8/8/8/8/K7 b - - 0 1', 1)
}
function gambleSeed(state, predicate) {
  const instance = state.hands[state.chess.turn()].find(item => item.definition.id === 'gamble')
  for (let index = 0; index < 1000; index++) {
    const seed = `checking-gamble-${index}`
    if (predicate(artifactRoll(`${seed}:gamble:${instance.id}`))) { state.seed = seed; return }
  }
  assert.fail('Missing deterministic Gamble seed.')
}

test('a Phase check immediately hands the turn to the opponent for either colour', () => {
  for (const player of ['w', 'b']) {
    const initial = checkingPhase(player), opponent = player === 'w' ? 'b' : 'w'
    const square = player === 'w' ? 'a1' : 'a8'
    const next = play(initial, 'phase', square)
    assert.equal(next.phase, 'artifact')
    assert.equal(next.chess.turn(), opponent)
    assert.equal(next.completedMoves, initial.completedMoves + 1)
    assert.equal(next.round.currentPlayer, opponent)
    assert.equal(next.round.movesRemaining[player], initial.round.movesRemaining[player] - 1)
    assert.equal(gameStatus(next).check, true)
    assert.equal(next.chess.fen().split(' ')[0], initial.chess.fen().split(' ')[0])
    assert.equal(next.chess.fen().split(' ')[5], player === 'b' ? '2' : '1')
    assert.equal(next.hands[player].length, 2)
    assert.equal(next.positions.length, initial.positions.length + 1)
    assert.strictEqual(undoGame(next).state, initial)
    assert.equal(initial.artifacts.pieces[square], undefined)
    assert.ok(dispatchGame(next, { type: 'place', player, cardId: next.hands[player][0].id, square: 'b3' }).error)
    assert.ok(actionCatalogue(next).every(entry => entry.action.player === undefined || entry.action.player === opponent))
  }
})

test('checking Reverse ends the turn, while a nonchecking Reverse remains free', () => {
  for (const player of ['w', 'b']) {
    const initial = player === 'w' ? setup('k7/8/8/8/8/8/N7/R6K w - - 0 2', 2) : setup('r6k/n7/8/8/8/8/8/K7 b - - 0 2', 3)
    const from = player === 'w' ? 'a2' : 'a7', to = player === 'w' ? 'c3' : 'c6'
    initial.artifacts.pieces[from] = card('reverse', player)
    initial.pieceOrigins[from] = to
    const result = dispatchGame(initial, { type: 'reverse', square: from })
    assert.equal(result.error, null)
    assert.equal(result.state.chess.turn(), player === 'w' ? 'b' : 'w')
    assert.equal(result.state.completedMoves, initial.completedMoves + 1)
    assert.equal(result.state.phase, 'artifact')
    assert.equal(result.state.chess.get(to).type, 'n')
    assert.equal(result.state.artifacts.pieces[from], undefined)
    assert.equal(gameStatus(result.state).check, true)
    assert.strictEqual(result.state.previous, initial)
    assert.equal(result.state.hands[player].length, 3)
  }
  const initial = setup('7k/8/8/8/8/2N5/8/K7 w - - 0 2', 2)
  initial.artifacts.pieces.c3 = card('reverse')
  initial.pieceOrigins.c3 = 'b1'
  const result = dispatchGame(initial, { type: 'reverse', square: 'c3' })
  assert.equal(result.error, null)
  assert.equal(result.state.chess.turn(), 'w')
  assert.equal(result.state.phase, 'artifact')
  assert.equal(result.state.completedMoves, 2)
})

test('nonchecking card play and Skip keep the chess move and counters unchanged', () => {
  const initial = createGameState('nonchecking-card')
  initial.hands.w = [card('phoenix-mark')]
  const next = play(initial, 'phoenix-mark', 'e2')
  assert.equal(next.phase, 'move')
  assert.equal(next.chess.turn(), 'w')
  assert.equal(next.completedMoves, 0)
  assert.equal(next.chess.fen(), initial.chess.fen())
  const skipped = dispatchGame(initial, { type: 'skip' }).state
  assert.equal(skipped.phase, 'move')
  assert.equal(skipped.completedMoves, 0)
})

test('a checking-card turn expires the previous en passant opportunity', () => {
  const initial = setup('k7/8/8/3pP3/8/8/P7/R6K w - d6 0 2', 2)
  assert.equal(initial.chess.fen().split(' ')[3], 'd6')
  const next = play(initial, 'phase', 'a1')
  assert.equal(next.chess.turn(), 'b')
  assert.equal(next.chess.fen().split(' ')[3], '-')
  assert.equal(next.chess.get('d5').type, 'p')
  assert.equal(next.chess.get('e5').type, 'p')
})

test('a checking sixth turn expires effects, detonates bombs, refreshes hands and replays atomically', () => {
  const initial = setup('r6k/p7/8/8/8/8/4P2P/K7 b - - 0 3', 5)
  initial.hands.b[1] = { ...initial.hands.b[1], locked: true }
  initial.artifacts.tiles = { e2: card('bomb', 'b'), c3: card('wall') }
  initial.frozen.h2 = 1; initial.frozenBy.h2 = 'b'
  initial.stasis.h2 = 6; initial.stasisBy.h2 = 'b'
  const next = play(initial, 'phase', 'a8')
  assert.equal(next.completedMoves, 6)
  assert.equal(next.round.currentRound, 2)
  assert.deepEqual(next.round.movesRemaining, { w: 3, b: 3 })
  assert.equal(next.chess.turn(), 'w')
  assert.equal(next.phase, 'artifact')
  assert.equal(next.artifacts.pieces.a8, undefined)
  assert.deepEqual(next.artifacts.tiles, {})
  assert.equal(next.chess.get('e2'), undefined)
  assert.deepEqual(next.frozen, {})
  assert.deepEqual(next.stasis, {})
  assert.equal(gameStatus(next).check, false, 'Phase expires after spending the checking turn')
  assert.equal(next.hands.w.length, 3)
  assert.equal(next.hands.b.length, 3)
  assert.equal(next.hands.b[0].id, initial.hands.b[1].id)
  assert.ok(next.actionLog.some(action => action.message.includes('Bomb destroyed')))
  assert.strictEqual(undoGame(next).state, initial)
  assert.deepEqual(play(initial, 'phase', 'a8').hands, next.hands)
  assert.ok(initial.chess.get('e2'))
  assert.ok(initial.artifacts.tiles.e2)
})

test('a checking card cannot finish a turn with its owner still in check', () => {
  const initial = setup('k6r/8/8/8/8/8/P7/R6K w - - 0 1')
  const result = dispatchGame(initial, { type: 'place', player: 'w', cardId: initial.hands.w[0].id, square: 'a1' })
  assert.ok(result.error)
  assert.strictEqual(result.state, initial)
  assert.equal(initial.hands.w.length, 3)
  assert.equal(initial.completedMoves, 0)
  assert.equal(initial.artifacts.pieces.a1, undefined)
  assert.ok(!actionCatalogue(initial).some(entry => entry.option.artifactId === 'phase' && entry.option.target === 'a1'))
})

test('a checking card is rejected atomically when round-end destruction exposes its king', () => {
  const initial = setup('r6k/p7/7n/8/8/8/8/K6R b - - 0 3', 5)
  initial.artifacts.tiles.h6 = card('bomb')
  assert.equal(safeFor(initial.chess, 'b', initial.artifacts), true)
  const result = dispatchGame(initial, { type: 'place', player: 'b', cardId: initial.hands.b[0].id, square: 'a8' })
  assert.ok(result.error)
  assert.strictEqual(result.state, initial)
  assert.ok(initial.chess.get('h6'))
  assert.ok(initial.artifacts.tiles.h6)
  assert.equal(initial.completedMoves, 5)
})

test('a safe checking card can rescue a player with no chess move without searching the opponent turn', () => {
  const initial = setup('k7/8/8/8/8/P7/R1q5/K7 w - - 0 1')
  initial.frozen = { a2: 1, a3: 1 }; initial.frozenBy = { a2: 'b', a3: 'b' }
  assert.equal(candidateMoves(initial).length, 0)
  assert.equal(gameStatus(initial).over, false)
  const next = play(initial, 'phase', 'a2')
  assert.equal(next.chess.turn(), 'b')
  assert.equal(next.completedMoves, 1)
  assert.equal(gameStatus(next).check, true)
  assert.equal(next.hands.b.length, 3, 'no opponent card was consumed by viability search')
})

test('Gamble availability never leaks whether a checking roll would expose its king at round end', () => {
  for (const upgrade of [false, true]) {
    const initial = setup('7k/8/7n/8/n7/8/8/K6R b - - 0 3', 5)
    initial.artifacts.tiles.h6 = card('bomb')
    gambleSeed(initial, roll => (roll >= 0.7) === upgrade)
    assert.equal(gameStatus(initial).over, false)
    assert.ok(!actionCatalogue(initial).some(entry => entry.option.artifactId === 'gamble' && entry.option.target === 'a4'))
    const result = dispatchGame(initial, { type: 'place', player: 'b', cardId: initial.hands.b[2].id, square: 'a4' })
    assert.ok(result.error)
    assert.strictEqual(result.state, initial)
    assert.equal(initial.chess.get('a4').type, 'n')
    assert.ok(initial.artifacts.tiles.h6)
  }
})

test('Gamble only hands off on its actual checking outcome and can deliver checkmate', () => {
  for (const upgrade of [false, true]) {
    const initial = setup('7k/6N1/5K2/8/8/8/8/8 w - - 0 1')
    initial.hands.w = [card('gamble')]; initial.hands.b = []
    gambleSeed(initial, roll => (roll >= 0.7) === upgrade)
    assert.equal(gameStatus(initial).over, false)
    const next = play(initial, 'gamble', 'g7')
    assert.equal(next.completedMoves, upgrade ? 1 : 0)
    assert.equal(next.chess.turn(), upgrade ? 'b' : 'w')
    assert.equal(next.phase, upgrade ? 'artifact' : 'move')
    assert.equal(gameStatus(next).reason, upgrade ? 'checkmate' : 'insufficient-material')
    if (upgrade) assert.equal(gameStatus(next).winner, 'w')
  }
})

test('headless observations, action permissions and turn caps follow the same checking-card handoff', () => {
  for (const player of ['w', 'b']) {
    const initial = checkingPhase(player), opponent = player === 'w' ? 'b' : 'w'
    const square = player === 'w' ? 'a1' : 'a8', action = `v1:play:0:${square}`
    const game = new HeadlessGame({ initialState: initial })
    assert.ok(game.observe(player).actionCandidates.some(candidate => candidate.id === action))
    assert.equal(game.step(action, player).accepted, true)
    const observation = game.observe(opponent)
    assert.equal(observation.toPlay, opponent)
    assert.equal(observation.phase, 'artifact')
    assert.equal(observation.check, true)
    assert.equal(observation.completedTurns, initial.completedMoves + 1)
    assert.deepEqual(game.observe(player).actionCandidates, [])
    assert.deepEqual(observation.artifacts.pieces, [], 'opponent cannot see the deployed Phase')
    assert.equal(game.statistics().artifactUsage.phase, 1)
    assert.equal(game.step('v1:skip', player).accepted, false)
    assert.equal(game.step('v1:skip', opponent).accepted, true)
    assert.equal(game.observe(opponent).phase, 'move')
    assert.equal(game.statistics().simulationErrors, 0)
    const capped = new HeadlessGame({ initialState: initial, maxTurns: initial.completedMoves + 1 })
    assert.equal(capped.step(action, player).accepted, true)
    assert.equal(capped.result().reason, 'max-turns')
    assert.equal(capped.result().truncated, true)
    assert.equal(capped.result().terminated, false)
  }
})

test('a checking card checkmate receives the same terminal training rewards as chess checkmate', () => {
  const initial = setup('7k/6N1/5K2/8/8/8/8/8 w - - 0 1')
  initial.hands = { w: [card('gamble')], b: [] }
  gambleSeed(initial, roll => roll >= 0.7)
  const game = new HeadlessGame({ initialState: initial, maxTurns: 1 })
  assert.equal(game.step('v1:play:0:g7', 'w').accepted, true)
  assert.deepEqual(game.result(), { terminal: true, terminated: true, truncated: false, winner: 'w', reason: 'checkmate', rewards: { w: 1, b: -1 } })
})
