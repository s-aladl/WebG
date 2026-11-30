import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { candidateMoves, gamePositionKey, reversePiece } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

function fixture() {
  const state = createGameState('reverse-king-safety')
  state.chess = new Chess('7k/8/2n5/8/1r6/8/8/K7 b - - 0 3')
  state.completedMoves = 5
  state.round = readRound(state.chess, 5)
  state.hands = { w: [], b: [] }
  const card = id => ({ id: `fixture:${id}`, definition: ARTIFACTS.find(artifact => artifact.id === id), owner: 'b', attachedAt: 3 })
  state.artifacts.pieces.b4 = card('reverse')
  state.pieceOrigins.b4 = 'a4'
  state.artifacts.tiles.c6 = card('bomb')
  state.positions = [gamePositionKey(state)]
  return state
}

test('externally constructed pre-handoff checking positions never permit king capture or crash bomb simulation', () => {
  const initial = fixture()
  // The live dispatcher now hands over a checking Reverse immediately. Keep
  // guarding raw/hypothetical positions that still have the attacker's FEN turn.
  const reverse = reversePiece(initial, 'b4')
  assert.ok(reverse)
  const state = { ...initial, ...reverse }
  assert.equal(state.phase, 'artifact')
  assert.ok(state.chess.moves({ verbose: true }).some(move => move.captured === 'k'), 'raw chess.js can propose a king capture in this artifact position')
  assert.doesNotThrow(() => gameStatus(state))
  assert.equal(gameStatus(state).over, false)
  assert.ok(candidateMoves(state).every(move => move.captured !== 'k'))
  const prepared = dispatchGame(state, { type: 'skip' }).state
  const invalid = dispatchGame(prepared, { type: 'move', from: 'a4', to: 'a1' })
  assert.ok(invalid.error)
  assert.strictEqual(invalid.state, prepared)
  const legal = dispatchGame(prepared, { type: 'move', from: 'h8', to: 'g8' })
  assert.equal(legal.error, null)
  assert.equal(legal.state.chess.get('a1').type, 'k')
  assert.equal(legal.state.chess.get('g8').type, 'k')
  assert.equal(legal.state.chess.get('c6'), undefined)
  assert.equal(legal.state.round.currentRound, 2)
  assert.equal(initial.chess.get('b4').type, 'r')
})

test('headless training handles the same Reverse/bomb position through its dispatcher', () => {
  const game = new HeadlessGame({ initialState: fixture() })
  assert.equal(game.step('v1:activate:reverse:b4', 'b').accepted, true)
  assert.equal(game.result().terminal, false)
  assert.equal(game.statistics().simulationErrors, 0)
  assert.ok(game.legalActions().every(action => action.id !== 'v1:move:a4:a1:-'))
  assert.equal(game.currentPlayer(), 'w')
  assert.equal(game.observe('w').phase, 'artifact')
  assert.equal(game.observe('w').currentRound, 2)
  assert.equal(game.observe('w').completedTurns, 6)
  assert.equal(game.observe('w').board.some(piece => piece.square === 'c6'), false)
  assert.equal(game.step('v1:skip', 'b').accepted, false)
  assert.equal(game.step('v1:skip', 'w').accepted, true)
  assert.equal(game.step('v1:move:a1:b1:-', 'w').accepted, true)
  assert.equal(game.statistics().simulationErrors, 0)
})
