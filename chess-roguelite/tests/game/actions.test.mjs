import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { actionCatalogue, playCardAction } from '../../src/game/actions.ts'
import { candidateMoves, gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, readRound } from '../../src/game/state.ts'

function card(artifactId, owner = 'w', attachedAt = -1) {
  return { id: `private-test-seed:${owner}:${artifactId}`, owner, attachedAt, definition: ARTIFACTS.find(artifact => artifact.id === artifactId) }
}

function setup(fen) {
  const state = createGameState('private-test-seed')
  if (fen) state.chess = new Chess(fen)
  state.round = readRound(state.chess, 0)
  state.hands = { w: ARTIFACTS.map(artifact => card(artifact.id)), b: ARTIFACTS.map(artifact => card(artifact.id, 'b')) }
  state.positions = [gamePositionKey(state)]
  return state
}

function apply(state, action) {
  const result = dispatchGame(state, action)
  assert.equal(result.error, null, JSON.stringify(action))
  assert.notStrictEqual(result.state, state)
  return result.state
}

function catalogueMove(state, from, to, promotion) {
  const entry = actionCatalogue(state).find(entry => entry.option.kind === 'move' && entry.option.from === from && entry.option.to === to && entry.option.promotion === promotion)
  assert.ok(entry, `catalogue move ${from}-${to}${promotion ?? ''}`)
  return entry
}

test('every listed artifact action is accepted by the authoritative dispatcher for both players', () => {
  for (const player of ['w', 'b']) {
    const state = setup()
    if (player === 'b') state.chess.load(state.chess.fen().replace(' w ', ' b '))
    state.round = readRound(state.chess, 0)
    state.positions = [gamePositionKey(state)]
    const before = JSON.stringify({ fen: state.chess.fen(), hands: state.hands, artifacts: state.artifacts, log: state.actionLog, positions: state.positions })
    const entries = actionCatalogue(state)
    assert.equal(new Set(entries.map(entry => entry.option.id)).size, entries.length)
    const played = entries.filter(entry => entry.option.kind === 'play')
    assert.deepEqual([...new Set(played.map(entry => entry.option.artifactId))].sort(), ARTIFACTS.map(artifact => artifact.id).sort())
    for (const entry of played) {
      assert.ok(entry.option.id.startsWith('v1:play:'))
      assert.equal(entry.option.id.includes('private-test-seed'), false)
      assert.equal(entry.action.player, player)
      const next = apply(state, entry.action)
      assert.equal(next.phase, 'move')
      assert.equal(next.chess.turn(), player)
      assert.equal(next.completedMoves, 0)
      // Reverse stays in hand as a pending card; every other play leaves the hand.
      assert.equal(next.hands[player].length, ARTIFACTS.length - (entry.option.artifactId === 'reverse' ? 0 : 1))
      assert.equal(JSON.stringify({ fen: state.chess.fen(), hands: state.hands, artifacts: state.artifacts, log: state.actionLog, positions: state.positions }), before)
    }
  }
})

test('the shared card action builder maps targetless Castle Seal and targeted cards for either owner', () => {
  for (const owner of ['w', 'b']) for (const definition of ARTIFACTS) {
    const instance = card(definition.id, owner)
    if (definition.id === 'castle-seal') {
      const expected = { type: 'castle-seal', player: owner, cardId: instance.id }
      assert.deepEqual(playCardAction(instance), expected)
      assert.deepEqual(playCardAction(instance, 'e4'), expected)
    } else {
      assert.equal(playCardAction(instance), null)
      assert.deepEqual(playCardAction(instance, 'e4'), { type: 'place', player: owner, cardId: instance.id, square: 'e4' })
    }
  }
})

test('catalogue gates action kinds by phase, excludes controls by default, and closes terminal matches', () => {
  const state = createGameState('catalogue-phases')
  const artifactActions = actionCatalogue(state)
  assert.ok(artifactActions.some(entry => entry.option.kind === 'skip'))
  assert.ok(artifactActions.some(entry => entry.option.kind === 'play'))
  assert.ok(artifactActions.every(entry => ['skip', 'play'].includes(entry.option.kind)))
  const controlled = actionCatalogue(state, { includeControls: true })
  assert.equal(controlled.filter(entry => entry.option.kind === 'lock').length, 3)
  assert.equal(controlled.filter(entry => entry.option.kind === 'resign').length, 1)
  for (const entry of controlled.filter(entry => ['lock', 'resign'].includes(entry.option.kind))) assert.equal(entry.action.player, 'w')
  const movedPhase = apply(state, { type: 'skip' })
  const moves = actionCatalogue(movedPhase)
  assert.equal(moves.length, 20)
  assert.ok(moves.every(entry => entry.option.kind === 'move'))
  for (const entry of moves) apply(movedPhase, entry.action)
  const terminal = apply(state, { type: 'resign', player: 'w' })
  assert.deepEqual(actionCatalogue(terminal), [])
  assert.deepEqual(actionCatalogue(terminal, { includeControls: true }), [])
  assert.deepEqual(actionCatalogue(setup('7k/8/8/8/8/8/8/K7 w - - 0 1')), [])
})

test('catalogue exposes each promotion distinctly and dispatches the chosen piece', () => {
  const state = setup('7k/P7/8/8/8/8/8/K7 w - - 0 1')
  state.phase = 'move'
  const entries = actionCatalogue(state).filter(entry => entry.option.from === 'a7' && entry.option.to === 'a8')
  assert.deepEqual(entries.map(entry => entry.option.promotion).sort(), ['b', 'n', 'q', 'r'])
  assert.equal(new Set(entries.map(entry => entry.option.id)).size, 4)
  for (const entry of entries) assert.equal(apply(state, entry.action).chess.get('a8').type, entry.option.promotion)
})

test('castling and en passant catalogue entries retain authoritative special-move effects', () => {
  const castling = setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
  castling.phase = 'move'
  for (const [destination, rookSquare] of [['g1', 'f1'], ['c1', 'd1']]) {
    const next = apply(castling, catalogueMove(castling, 'e1', destination).action)
    assert.equal(next.chess.get(destination).type, 'k')
    assert.equal(next.chess.get(rookSquare).type, 'r')
    assert.equal(next.completedMoves, 1)
  }
  const enPassant = setup('7k/8/8/3pP3/8/8/8/K7 w - d6 0 1')
  enPassant.phase = 'move'
  const next = apply(enPassant, catalogueMove(enPassant, 'e5', 'd6').action)
  assert.equal(next.chess.get('d5'), undefined)
  assert.equal(next.chess.get('d6').type, 'p')
  assert.equal(next.chess.get('d6').color, 'w')
})

test('Phase catalogue adds custom movement without adding friendly landing squares', () => {
  let state = setup()
  state = apply(state, playCardAction(state.hands.w.find(instance => instance.definition.id === 'phase'), 'a1'))
  const entries = actionCatalogue(state)
  assert.equal(entries.some(entry => entry.option.from === 'a1' && entry.option.to === 'a2'), false)
  const next = apply(state, catalogueMove(state, 'a1', 'a4').action)
  assert.equal(next.chess.get('a4').type, 'r')
  assert.equal(next.chess.get('a2').type, 'p')
  assert.equal(next.artifacts.pieces.a4.definition.id, 'phase')
})

test('Mimic catalogue rejects mirrored king captures and executes both linked moves', () => {
  let state = setup('1n6/8/2k5/8/8/8/8/1N2K3 w - - 0 1')
  state = apply(state, playCardAction(state.hands.w.find(instance => instance.definition.id === 'mimic'), 'b1'))
  assert.ok(state.chess.moves({ square: 'b1', verbose: true }).some(move => move.to === 'c3'))
  assert.equal(actionCatalogue(state).some(entry => entry.option.from === 'b1' && entry.option.to === 'c3'), false)
  const next = apply(state, catalogueMove(state, 'b1', 'a3').action)
  assert.equal(next.chess.get('a3').color, 'w')
  assert.equal(next.chess.get('a6').color, 'b')
  assert.equal(next.chess.get('b8'), undefined)
  assert.equal(next.completedMoves, 1)
})

test('Reverse activation appears only on a later own Artifact Phase and preserves that phase', () => {
  let state = setup()
  state = apply(state, playCardAction(state.hands.w.find(instance => instance.definition.id === 'reverse'), 'e2'))
  assert.equal(actionCatalogue(state).some(entry => entry.option.kind === 'activate'), false)
  state = apply(state, catalogueMove(state, 'e2', 'e4').action)
  assert.equal(actionCatalogue(state).some(entry => entry.option.kind === 'activate'), false)
  state = apply(state, { type: 'skip' })
  state = apply(state, catalogueMove(state, 'g8', 'f6').action)
  const activation = actionCatalogue(state).find(entry => entry.option.id === 'v1:activate:reverse:e4')
  assert.ok(activation)
  const next = apply(state, activation.action)
  assert.equal(next.chess.get('e2').type, 'p')
  assert.equal(next.chess.get('e4'), undefined)
  assert.equal(next.phase, 'artifact')
  assert.equal(next.completedMoves, state.completedMoves)
  assert.equal(actionCatalogue(next).some(entry => entry.option.kind === 'activate'), false)
})

test('candidate cache invalidates for same-identity board and nested effect fixture mutations', () => {
  const state = setup()
  state.phase = 'move'
  const pawnDestinations = () => candidateMoves(state, 'e2').map(move => move.to).sort()
  assert.deepEqual(pawnDestinations(), ['e3', 'e4'])
  state.frozen.e2 = 1
  assert.deepEqual(pawnDestinations(), [])
  delete state.frozen.e2
  assert.deepEqual(pawnDestinations(), ['e3', 'e4'])
  state.artifacts.tiles.e3 = card('wall')
  assert.deepEqual(pawnDestinations(), [])
  delete state.artifacts.tiles.e3
  assert.deepEqual(pawnDestinations(), ['e3', 'e4'])
  assert.deepEqual(candidateMoves(state, 'a1'), [])
  state.artifacts.pieces.a1 = card('phase')
  assert.ok(candidateMoves(state, 'a1').some(move => move.to === 'a4'))
  state.artifacts.pieces.a1.definition = ARTIFACTS.find(artifact => artifact.id === 'hunger')
  assert.deepEqual(candidateMoves(state, 'a1'), [])
  const sameChess = state.chess
  state.chess.move('e4')
  assert.strictEqual(state.chess, sameChess)
  assert.deepEqual(pawnDestinations(), [])
  assert.ok(candidateMoves(state, 'e7').some(move => move.to === 'e5'))
  state.chess.undo()
  assert.deepEqual(pawnDestinations(), ['e3', 'e4'])
  assert.deepEqual(candidateMoves(state, 'invalid'), [])
})

test('editing returned move descriptors cannot corrupt later catalogue or move validation', () => {
  const state = setup()
  state.phase = 'move'
  const moves = candidateMoves(state, 'e2')
  moves[0].to = 'e8'
  moves[1].from = 'a1'
  assert.deepEqual(candidateMoves(state, 'e2').map(move => move.to).sort(), ['e3', 'e4'])
  assert.ok(catalogueMove(state, 'e2', 'e4'))
  assert.equal(dispatchGame(state, { type: 'move', from: 'e2', to: 'e8' }).state, state)
})
