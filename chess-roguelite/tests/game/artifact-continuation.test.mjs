import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { ARTIFACTS, artifactRoll } from '../../src/game/artifacts.ts'
import { candidateMoves, gamePositionKey, placementError } from '../../src/game/artifactRules.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

function card(id, owner = 'w', attachedAt = -1) {
  return { id: `continuation:${owner}:${id}`, owner, attachedAt, definition: ARTIFACTS.find(artifact => artifact.id === id) }
}

function setup(fen, cards = [], { seed = 'continuation', completedMoves = 0 } = {}) {
  const state = createGameState(seed)
  state.chess = new Chess(fen)
  state.completedMoves = completedMoves
  state.round = readRound(state.chess, completedMoves)
  state.hands = { w: [], b: [] }
  state.hands[state.chess.turn()] = cards.map(id => card(id, state.chess.turn()))
  state.positions = [gamePositionKey(state)]
  return state
}

function apply(state, action) {
  const result = dispatchGame(state, action)
  assert.equal(result.error, null, JSON.stringify(action))
  return result.state
}

function play(state, id, square) {
  const player = state.chess.turn()
  const instance = state.hands[player].find(item => item.definition.id === id)
  assert.ok(instance)
  return apply(state, { type: 'place', player, cardId: instance.id, square })
}

function seedForGamble(predicate) {
  for (let index = 0; index < 1000; index++) {
    const seed = `continuation-roll-${index}`
    if (predicate(artifactRoll(`${seed}:gamble:${card('gamble').id}`))) return seed
  }
  assert.fail('Expected a deterministic Gamble seed in the requested outcome band.')
}

const blockedPawn = '7r/8/8/8/8/n7/P1k5/K7 w - - 0 1'

function phoenixEscape() {
  const state = setup('8/8/8/8/8/1bk5/8/KR5r w - - 0 1', ['phoenix-mark'])
  state.artifacts.tiles = { c1: card('mine', 'b'), d1: card('wall', 'b') }
  state.positions = [gamePositionKey(state)]
  return state
}

function mimicEscape() {
  const state = setup('kr5R/8/1BKN4/8/8/3n4/8/8 b - - 0 3', ['mimic'], { completedMoves: 5 })
  state.artifacts.tiles.b8 = card('bomb', 'w')
  state.frozen.b8 = 1
  state.frozenBy.b8 = 'w'
  state.positions = [gamePositionKey(state)]
  return state
}

function reverseThenPhoenix() {
  const state = setup('8/8/8/8/8/1bk5/3n4/KR5r w - - 0 2', ['phoenix-mark'], { completedMoves: 2 })
  state.artifacts.tiles = { c1: card('wall', 'b'), e1: card('mine', 'b'), f1: card('wall', 'b') }
  state.artifacts.pieces.b1 = card('reverse', 'w', 0)
  state.pieceOrigins.b1 = 'd1'
  state.positions = [gamePositionKey(state)]
  return state
}

test('Gamble can rescue a blocked position without revealing its actual random outcome', () => {
  const statuses = []
  for (const [seed, expected] of [[seedForGamble(roll => roll < 0.6), undefined], [seedForGamble(roll => roll >= 0.95), 'q']]) {
    const initial = setup(blockedPawn, ['gamble'], { seed })
    assert.equal(candidateMoves(initial).length, 0)
    assert.equal(placementError(initial, initial.hands.w[0], 'a2'), null)
    const status = gameStatus(initial)
    assert.equal(status.over, false)
    statuses.push(status)
    assert.ok(actionCatalogue(initial).some(entry => entry.option.artifactId === 'gamble' && entry.option.target === 'a2'))
    const next = play(initial, 'gamble', 'a2')
    assert.equal(next.chess.get('a2')?.type, expected)
    assert.equal(next.phase, expected === 'q' ? 'artifact' : 'move')
    assert.equal(next.chess.turn(), expected === 'q' ? 'b' : 'w')
    assert.equal(next.completedMoves, expected === 'q' ? 1 : 0)
    assert.ok(candidateMoves(next).length > 0)
    assert.equal(gameStatus(next).over, false)
  }
  assert.deepEqual(statuses[0], statuses[1])
})

test('Phoenix is offered when preventing a mine death makes the chess move safe', () => {
  const initial = phoenixEscape()
  assert.equal(candidateMoves(initial).length, 0)
  assert.equal(initial.chess.isCheck(), false)
  assert.equal(gameStatus(initial).over, false)
  const protectedState = play(initial, 'phoenix-mark', 'b1')
  assert.deepEqual(candidateMoves(protectedState).map(move => move.lan), ['b1c1'])
  const next = apply(protectedState, { type: 'move', from: 'b1', to: 'c1' })
  assert.equal(next.chess.get('c1').type, 'r')
  assert.equal(next.artifacts.tiles.c1, undefined)
  assert.equal(next.artifacts.pieces.c1, undefined)
  assert.equal(next.completedMoves, 1)
})

test('Mimic may rescue a round-ending bomb position through its forced mirrored movement', () => {
  const initial = mimicEscape()
  assert.equal(candidateMoves(initial).length, 0)
  assert.equal(gameStatus(initial).over, false)
  const linked = play(initial, 'mimic', 'd3')
  assert.deepEqual(candidateMoves(linked).map(move => move.lan).sort(), ['d3c1', 'd3e1'])
  const next = apply(linked, { type: 'move', from: 'd3', to: 'e1' })
  assert.equal(next.chess.get('e1').color, 'b')
  assert.equal(next.chess.get('e8').color, 'w')
  assert.equal(next.chess.get('b8'), undefined)
  assert.equal(next.chess.get('a8').type, 'k')
  assert.equal(next.round.currentRound, 2)
})

test('free Reverse can be followed by a card even when Reverse alone leaves no legal move', () => {
  const initial = reverseThenPhoenix()
  assert.equal(candidateMoves(initial).length, 0)
  assert.equal(placementError(initial, initial.hands.w[0], 'b1'), 'That piece already carries an artifact.')
  assert.equal(gameStatus(initial).over, false)
  const reversed = apply(initial, { type: 'reverse', square: 'b1' })
  assert.equal(reversed.phase, 'artifact')
  assert.equal(reversed.completedMoves, 2)
  assert.equal(candidateMoves(reversed).length, 0)
  assert.equal(gameStatus(reversed).over, false)
  const protectedState = play(reversed, 'phoenix-mark', 'd1')
  assert.deepEqual(candidateMoves(protectedState).map(move => move.lan), ['d1e1'])
  assert.equal(apply(protectedState, { type: 'move', from: 'd1', to: 'e1' }).completedMoves, 3)
})

test('non-rescuing cards do not postpone stalemate and cards cannot rescue the Chess Move Phase', () => {
  const noEscape = setup(blockedPawn, ['mine', 'clear', 'castle-seal'])
  assert.equal(candidateMoves(noEscape).length, 0)
  assert.equal(gameStatus(noEscape).reason, 'stalemate')
  assert.equal(actionCatalogue(noEscape).length, 0)
  const tooLate = { ...phoenixEscape(), phase: 'move' }
  assert.equal(gameStatus(tooLate).reason, 'stalemate')
  const result = dispatchGame(tooLate, { type: 'place', player: 'w', cardId: tooLate.hands.w[0].id, square: 'b1' })
  assert.ok(result.error)
  assert.strictEqual(result.state, tooLate)
})

test('genuine checkmate remains terminal when no artifact can restore a safe move', () => {
  const state = setup('8/8/8/8/8/2k5/1q6/K7 w - - 0 1', ['mine', 'stasis', 'clear'])
  assert.equal(state.chess.isCheckmate(), true)
  assert.equal(gameStatus(state).reason, 'checkmate')
  assert.equal(gameStatus(state).winner, 'b')
  assert.deepEqual(actionCatalogue(state), [])
})

test('insufficient material allows Gamble when an upgrade could restore mating material, regardless of its roll', () => {
  const statuses = []
  for (const [seed, upgrades] of [[seedForGamble(roll => roll < 0.7), false], [seedForGamble(roll => roll >= 0.7), true]]) {
    const initial = setup('7k/8/8/8/8/8/8/KN6 w - - 0 1', ['gamble'], { seed })
    assert.equal(initial.chess.isInsufficientMaterial(), true)
    statuses.push(gameStatus(initial))
    assert.equal(gameStatus(initial).over, false)
    const next = play(initial, 'gamble', 'b1')
    assert.equal(next.chess.get('b1')?.type, upgrades ? 'q' : undefined)
    assert.equal(gameStatus(next).over, !upgrades)
    if (!upgrades) assert.equal(gameStatus(next).reason, 'insufficient-material')
  }
  assert.deepEqual(statuses[0], statuses[1])
  const nonHelpful = setup('7k/8/8/8/8/8/8/KN6 w - - 0 1', ['mine', 'phoenix-mark'])
  assert.equal(gameStatus(nonHelpful).reason, 'insufficient-material')
  assert.equal(gameStatus({ ...setup('7k/8/8/8/8/8/8/KN6 w - - 0 1', ['gamble']), phase: 'move' }).reason, 'insufficient-material')
})

test('Hunger may convert same-colour bishop material into a queen on a successful capture', () => {
  const fen = '7k/8/8/8/5b2/8/8/K1B5 w - - 0 1'
  const initial = setup(fen, ['hunger'])
  assert.equal(initial.chess.isInsufficientMaterial(), true)
  assert.equal(gameStatus(initial).over, false)
  const hungry = play(initial, 'hunger', 'c1')
  assert.equal(hungry.chess.isInsufficientMaterial(), true)
  assert.equal(gameStatus(hungry).over, false)
  const fed = apply(hungry, { type: 'move', from: 'c1', to: 'f4' })
  assert.equal(fed.chess.get('f4').type, 'q')
  assert.equal(fed.chess.get('f4').color, 'w')
  assert.equal(fed.artifacts.pieces.f4, undefined)
  assert.equal(fed.chess.isInsufficientMaterial(), false)
  assert.equal(gameStatus(fed).over, false)
  assert.equal(gameStatus(setup(fen)).reason, 'insufficient-material')
  for (const protection of ['frozen', 'phoenix']) {
    const ineffective = setup(fen)
    ineffective.phase = 'move'
    ineffective.artifacts.pieces.c1 = card('hunger')
    if (protection === 'frozen') {
      ineffective.frozen.c1 = 1
      ineffective.frozenBy.c1 = 'b'
    } else ineffective.artifacts.pieces.f4 = card('phoenix-mark', 'b')
    assert.equal(gameStatus(ineffective).reason, 'insufficient-material', protection)
  }
})

test('fifty-move eligibility is reconsidered after an artifact that resets the clock', () => {
  const fen = '7k/7r/8/8/8/8/8/KN6 w - - 100 51'
  const initial = setup(fen, ['gamble'])
  assert.equal(gameStatus(initial).over, false)
  const next = play(initial, 'gamble', 'b1')
  assert.equal(next.chess.fen().split(' ')[4], '0')
  assert.equal(gameStatus(next).over, false)
  assert.equal(gameStatus(setup(fen, ['mine', 'clear'])).reason, 'fifty-move')
  assert.equal(gameStatus({ ...initial, phase: 'move' }).reason, 'fifty-move')
})

test('a repetition escape must actually change the repetition key', () => {
  const fen = '7k/7r/8/8/8/8/8/KR6 w - - 0 1'
  const initial = setup(fen, ['wall'])
  const repeated = gamePositionKey(initial)
  initial.positions = [repeated, repeated, repeated]
  assert.equal(gameStatus(initial).over, false)
  const next = play(initial, 'wall', 'e4')
  assert.notEqual(gamePositionKey(next), repeated)
  assert.equal(gameStatus(next).over, false)
  const noOp = setup(fen, ['clear', 'castle-seal'])
  noOp.positions = [gamePositionKey(noOp), gamePositionKey(noOp), gamePositionKey(noOp)]
  assert.equal(gameStatus(noOp).reason, 'threefold')
  assert.equal(gameStatus({ ...initial, phase: 'move' }).reason, 'threefold')
})

test('continuation searches preserve every input snapshot, hand, effect and random outcome', () => {
  for (const initial of [phoenixEscape(), mimicEscape(), reverseThenPhoenix(), setup(blockedPawn, ['gamble'])]) {
    const chess = initial.chess
    const snapshot = () => JSON.stringify({ ...initial, chess: initial.chess.fen() })
    const before = snapshot()
    const first = gameStatus(initial)
    assert.equal(first.over, false)
    assert.deepEqual(gameStatus(initial), first)
    assert.strictEqual(initial.chess, chess)
    assert.equal(snapshot(), before)
    assert.equal(initial.chess.history().length, 0)
  }
})

test('headless fixtures use the same artifact continuation rules and preserve their trusted input', () => {
  const initial = reverseThenPhoenix()
  const game = new HeadlessGame({ initialState: initial, maxTurns: 20, maxActions: 30 })
  assert.equal(game.result().terminal, false)
  assert.ok(game.legalActions().some(action => action.id === 'v1:activate:reverse:b1'))
  assert.equal(game.step('v1:activate:reverse:b1', 'w').accepted, true)
  assert.equal(game.result().terminal, false)
  const phoenix = game.legalActions().find(action => action.artifactId === 'phoenix-mark' && action.target === 'd1')
  assert.ok(phoenix)
  assert.equal(game.step(phoenix.id, 'w').accepted, true)
  assert.equal(game.step('v1:move:d1:e1:-', 'w').accepted, true)
  assert.equal(game.statistics().completedTurns, 3)
  assert.equal(initial.chess.get('b1').type, 'r')
  assert.equal(initial.artifacts.pieces.b1.definition.id, 'reverse')
  assert.equal(initial.completedMoves, 2)
})

test('headless scenario inputs are detached, reject mismatched seeds, and reset to standard chess', () => {
  const initial = reverseThenPhoenix()
  // Own local definition objects so this fixture cannot mutate the shared pool.
  initial.hands.w[0] = { ...initial.hands.w[0], definition: { ...initial.hands.w[0].definition, visual: { ...initial.hands.w[0].definition.visual } } }
  initial.artifacts.tiles.c1 = { ...initial.artifacts.tiles.c1, definition: { ...initial.artifacts.tiles.c1.definition, visual: { ...initial.artifacts.tiles.c1.definition.visual } } }
  assert.throws(() => new HeadlessGame({ initialState: initial, seed: 'different-seed' }), RangeError)
  const game = new HeadlessGame({ initialState: initial, seed: initial.seed })
  const before = { w: game.observe('w'), b: game.observe('b'), result: game.result() }
  initial.chess.remove('b1')
  initial.hands.w[0].locked = true
  initial.hands.w[0].definition.name = 'Mutated card'
  initial.hands.w[0].definition.visual.symbol = '!'
  initial.artifacts.tiles.c1.definition.name = 'Mutated wall'
  initial.artifacts.tiles.c1.definition.visual.symbol = '?'
  initial.artifacts.pieces.b1.attachedAt = 100
  initial.pieceOrigins.b1 = 'a3'
  initial.frozen.b1 = 9
  initial.frozenBy.b1 = 'b'
  initial.stasis.b1 = 100
  initial.stasisBy.b1 = 'b'
  initial.mimics.push({ id: 'mutated-link', owner: 'w', a: 'b1', b: 'b8' })
  initial.round.movesRemaining.w = 0
  initial.round.currentRound = 99
  initial.positions.push(gamePositionKey(initial))
  initial.actionLog.push({ type: 'activated', artifactId: 'mutated', square: 'a1', message: 'Mutated event' })
  assert.deepEqual({ w: game.observe('w'), b: game.observe('b'), result: game.result() }, before)
  const reset = game.reset()
  assert.equal(reset.fen, new Chess().fen())
  assert.equal(reset.currentRound, 1)
  assert.equal(reset.completedTurns, 0)
  assert.deepEqual(reset.artifacts, { tiles: [], pieces: [] })
})
