import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'

// A chess move may be made straight from the Artifact Phase: it skips the card and
// moves as one action. Skip remains the explicit "accept the result" action.
const comparable = state => ({ fen: state.chess.fen(), phase: state.phase, completedMoves: state.completedMoves, round: state.round, hands: state.hands,
  artifacts: state.artifacts, actionLog: state.actionLog, positions: state.positions, lastMove: state.lastMove?.lan })

test('moving during the Artifact Phase equals Skip then the same move', () => {
  const start = createGameState('direct-move')
  assert.equal(start.phase, 'artifact')
  const direct = dispatchGame(start, { type: 'move', from: 'g1', to: 'f3' })
  assert.equal(direct.error, null)
  const skipped = dispatchGame(dispatchGame(start, { type: 'skip' }).state, { type: 'move', from: 'g1', to: 'f3' })
  assert.deepEqual(comparable(direct.state), comparable(skipped.state))
  assert.equal(direct.state.chess.turn(), 'b', 'the move ends the turn')
  assert.equal(direct.state.phase, 'artifact', 'the opponent starts in their Artifact Phase')
  // Promotions pass through the same way.
  const promo = createGameState('direct-move')
  promo.chess = new Chess('7k/P7/8/8/8/8/8/K7 w - - 0 1')
  promo.positions = [gamePositionKey(promo)]
  assert.equal(dispatchGame(promo, { type: 'move', from: 'a7', to: 'a8', promotion: 'n' }).state.chess.get('a8')?.type, 'n')
})

test('a refused direct move changes nothing and leaves the Artifact Phase open', () => {
  const start = createGameState('direct-move')
  const before = JSON.stringify(comparable(start))
  const result = dispatchGame(start, { type: 'move', from: 'e2', to: 'e5' })
  assert.notEqual(result.error, null)
  assert.equal(result.state, start)
  assert.equal(JSON.stringify(comparable(start)), before)
  assert.equal(result.state.phase, 'artifact')
})

test('the AI action catalogue is unchanged: moves are still offered only in the Chess Move Phase', () => {
  const start = createGameState('direct-move')
  const options = actionCatalogue(start).map(entry => entry.option.kind)
  assert.ok(options.includes('skip'))
  assert.equal(options.includes('move'), false)
})

test('when only an artifact could avoid the result, continuation is reported and Skip accepts it', () => {
  const gamble = { id: 'direct:gamble', owner: 'w', definition: ARTIFACTS.find(artifact => artifact.id === 'gamble') }
  const state = createGameState('direct-move')
  state.chess = new Chess('7k/7r/8/8/8/8/8/KN6 w - - 100 51') // fifty-move rule, but Gamble can reset the clock
  state.round = readRound(state.chess, 0)
  state.hands = { w: [gamble], b: [] }
  state.positions = [gamePositionKey(state)]
  const status = gameStatus(state)
  assert.equal(status.over, false)
  assert.equal(status.continuation, true)
  assert.match(status.description, /accept the result/)
  // A plain move cannot bypass the drawn result; it is refused atomically.
  const moved = dispatchGame(state, { type: 'move', from: 'b1', to: 'c3' })
  assert.notEqual(moved.error, null)
  assert.equal(moved.state, state)
  // Skip accepts the draw.
  const accepted = dispatchGame(state, { type: 'skip' }).state
  assert.equal(gameStatus(accepted).over, true)
  assert.equal(gameStatus(accepted).reason, 'fifty-move')
  // An ordinary position has no continuation to accept.
  assert.equal(gameStatus(createGameState('direct-move')).continuation, false)
})
