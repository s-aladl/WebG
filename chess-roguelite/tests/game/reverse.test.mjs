import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { actionCatalogue } from '../../src/game/actions.ts'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, readRound } from '../../src/game/state.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

// Reverse: placing it uses the card play and leaves the card in hand (pending).
// On the owner's next turn, activating it from the hand is free. If unused by the
// end of that turn, the card and attachment lapse. A pending card survives refresh.
const card = (id, owner = 'w') => ({ id: `rev:${owner}:${id}`, owner, definition: ARTIFACTS.find(a => a.id === id) })
function setup(fen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', white = ['reverse', 'mine', 'wall'], black = ['clear', 'stasis', 'phoenix-mark']) {
  const state = createGameState('reverse-rules')
  state.chess = new Chess(fen)
  state.completedMoves = 0
  state.round = readRound(state.chess, 0)
  state.hands = { w: white.map(id => card(id, 'w')), b: black.map(id => card(id, 'b')) }
  state.positions = [gamePositionKey(state)]
  return state
}
function act(state, action) {
  const result = dispatchGame(state, action)
  assert.equal(result.error, null, JSON.stringify(action))
  return result.state
}
const turn = (state, from, to) => act(state.phase === 'artifact' ? act(state, { type: 'skip' }) : state, { type: 'move', from, to })
const placeReverse = (state, square) => act(state, { type: 'place', player: 'w', cardId: 'rev:w:reverse', square })

test('placing Reverse uses the card play and keeps the card in hand, pending', () => {
  const placed = placeReverse(setup(), 'g1')
  assert.equal(placed.phase, 'move', 'the Artifact Phase is spent')
  assert.deepEqual(placed.hands.w.map(c => [c.definition.id, !!c.pending]), [['reverse', true], ['mine', false], ['wall', false]])
  assert.equal(placed.artifacts.pieces.g1.id, 'rev:w:reverse')
  // It cannot be placed again, on this or any later turn.
  let state = turn(turn(placed, 'g1', 'f3'), 'e7', 'e5')
  assert.ok(dispatchGame(state, { type: 'place', player: 'w', cardId: 'rev:w:reverse', square: 'b1' }).error)
  assert.ok(!actionCatalogue(state).some(entry => entry.option.kind === 'play' && entry.option.artifactId === 'reverse'))
})

test('activating on the next turn is free, removes the card and keeps the Artifact Phase open', () => {
  let state = turn(placeReverse(setup(), 'g1'), 'g1', 'f3')
  state = turn(state, 'e7', 'e5')
  assert.ok(actionCatalogue(state).some(entry => entry.option.id === 'v1:activate:reverse:f3'))
  const reversed = act(state, { type: 'reverse', square: 'f3' })
  assert.equal(reversed.chess.get('g1')?.type, 'n')
  assert.equal(reversed.artifacts.pieces.g1, undefined)
  assert.deepEqual(reversed.hands.w.map(c => c.definition.id), ['mine', 'wall'])
  assert.equal(reversed.phase, 'artifact', 'free: another card can still be played')
  assert.equal(reversed.completedMoves, state.completedMoves)
  const thenMine = act(reversed, { type: 'place', player: 'w', cardId: 'rev:w:mine', square: 'a3' })
  assert.equal(thenMine.phase, 'move')
})

test('Reverse cannot be activated on the turn it was placed', () => {
  const placed = placeReverse(setup(), 'g1')
  assert.ok(!actionCatalogue(placed).some(entry => entry.option.kind === 'activate'))
  assert.ok(dispatchGame({ ...placed, phase: 'artifact' }, { type: 'reverse', square: 'g1' }).error)
})

test('an unused Reverse lapses at the end of its owner\'s next turn', () => {
  let state = turn(turn(placeReverse(setup(), 'g1'), 'g1', 'f3'), 'e7', 'e5')
  assert.ok(state.hands.w.some(c => c.pending), 'still available during the activation turn')
  state = turn(state, 'd2', 'd4') // skips Reverse and moves
  assert.equal(state.artifacts.pieces.f3, undefined)
  assert.deepEqual(state.hands.w.map(c => c.definition.id), ['mine', 'wall'])
  assert.ok(state.actionLog.some(entry => entry.type === 'expired' && entry.artifactId === 'rev:w:reverse'))
})

test('a pending Reverse survives the refresh, then lapses if unused', () => {
  // Placed on White's third turn of round 1 (completedMoves 4); the refresh comes
  // before White's next turn and keeps the pending card.
  let state = setup()
  state = turn(state, 'a2', 'a3'); state = turn(state, 'a7', 'a6'); state = turn(state, 'b2', 'b3'); state = turn(state, 'b7', 'b6')
  state = turn(placeReverse(state, 'g1'), 'g1', 'f3')
  state = turn(state, 'h7', 'h6') // completes round 1: refresh
  assert.equal(state.round.currentRound, 2)
  const pending = state.hands.w.filter(c => c.pending)
  assert.deepEqual(pending.map(c => c.id), ['rev:w:reverse'], 'pending Reverse survives the refresh')
  assert.equal(state.hands.w.length, 3)
  assert.equal(state.hands.w.filter(c => c.definition.id === 'reverse').length, 1, 'no duplicate Reverse dealt')
  state = turn(state, 'c2', 'c3') // round 2, White does not reverse
  assert.ok(!state.hands.w.some(c => c.definition.id === 'reverse'))
  assert.equal(state.artifacts.pieces.f3, undefined)
})

test('a lapse on the round-ending turn happens before the refresh, which refills the slot', () => {
  // Black places Reverse on turn 3; its activation turn (5) also ends the round.
  let state = setup(undefined, ['mine', 'wall', 'freeze'], ['reverse', 'clear', 'stasis'])
  state = turn(state, 'a2', 'a3'); state = turn(state, 'a7', 'a6'); state = turn(state, 'b2', 'b3')
  state = act(state, { type: 'place', player: 'b', cardId: 'rev:b:reverse', square: 'g8' })
  state = act(state, { type: 'move', from: 'g8', to: 'f6' })
  state = turn(state, 'c2', 'c3')
  assert.ok(state.hands.b.some(c => c.pending), 'pending during the activation turn')
  state = turn(state, 'h7', 'h6') // unused; this completes the round
  assert.equal(state.round.currentRound, 2)
  assert.equal(state.artifacts.pieces.f6, undefined)
  assert.equal(state.hands.b.length, 3, 'the refresh refilled the lapsed slot')
  assert.ok(!state.hands.b.some(c => c.pending))
})

test('a pending card is removed when its bearer is captured', () => {
  let captured = setup('4k3/8/8/8/8/2p5/8/2B1K3 w - - 0 1')
  captured = turn(placeReverse(captured, 'c1'), 'c1', 'b2')
  captured = act(act(captured, { type: 'skip' }), { type: 'move', from: 'c3', to: 'b2' })
  assert.equal(captured.artifacts.pieces.b2, undefined)
  assert.ok(!captured.hands.w.some(c => c.pending), 'card removed with its captured bearer')
})

test('observations and the computer follow the pending Reverse rules', () => {
  let state = turn(turn(placeReverse(setup(), 'g1'), 'g1', 'f3'), 'e7', 'e5')
  const game = new HeadlessGame({ initialState: state, seed: state.seed })
  const observation = game.observe('w')
  assert.deepEqual(observation.hand.map(c => [c.artifactId, c.pending]), [['reverse', true], ['mine', false], ['wall', false]])
  assert.ok(observation.actionCandidates.some(action => action.id === 'v1:activate:reverse:f3'))
  assert.ok(!observation.actionCandidates.some(action => action.kind === 'play' && action.artifactId === 'reverse'))
  assert.equal(game.step('v1:activate:reverse:f3', 'w').accepted, true)
  assert.deepEqual(game.observe('w').hand.map(c => c.artifactId), ['mine', 'wall'])
  assert.equal(game.observe('b').opponentHandCount, 2)
})
