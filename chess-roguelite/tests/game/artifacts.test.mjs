import test from 'node:test'
import assert from 'node:assert/strict'
import { ARTIFACTS, dealArtifacts } from '../../src/game/artifacts.ts'
import { createGameState, moveGame, undoGame, dispatchGame } from '../../src/game/state.ts'
const opening = [['e2','e4'], ['e7','e5'], ['g1','f3'], ['b8','c6'], ['f1','c4'], ['g8','f6'], ['d2','d3']]
function move(state, pair) {
  if (state.phase === 'artifact') state = dispatchGame(state, { type: 'skip' }).state
  const result = moveGame(state, ...pair)
  assert.ok(result)
  return result.state
}
function definitionIds(hand) { return hand.map(card => card.definition.id) }
test('database contains all fifteen artifacts and each has complete display metadata', () => {
  assert.equal(ARTIFACTS.length, 15)
  assert.equal(new Set(ARTIFACTS.map(a => a.id)).size, 15)
  for (const artifact of ARTIFACTS) {
    assert.ok(artifact.name && artifact.description && artifact.visual.symbol)
    assert.ok(['Piece','Square'].includes(artifact.type))
    assert.ok(['Common','Rare','Epic','Legendary'].includes(artifact.rarity))
  }
})
test('initial hands have exactly three distinct definitions and six unique card IDs', () => {
  for (let i = 0; i < 100; i++) {
    const state = createGameState(`sample-${i}`)
    for (const hand of Object.values(state.hands)) {
      assert.equal(hand.length, 3)
      assert.equal(new Set(definitionIds(hand)).size, 3)
    }
    assert.equal(new Set([...state.hands.w, ...state.hands.b].map(c => c.id)).size, 6)
    assert.deepEqual(state.hands, dealArtifacts(state.seed, 1))
  }
})
test('player streams are independent, can overlap, and both sample the full database', () => {
  const seen = { w: new Set(), b: new Set() }
  let overlap = false
  let different = false
  for (let i = 0; i < 100; i++) {
    const hands = dealArtifacts(`independent-${i}`, 1)
    const white = definitionIds(hands.w)
    const black = definitionIds(hands.b)
    white.forEach(id => seen.w.add(id)); black.forEach(id => seen.b.add(id))
    overlap ||= white.some(id => black.includes(id))
    different ||= white.join() !== black.join()
  }
  assert.equal(overlap, true); assert.equal(different, true)
  assert.equal(seen.w.size, 15); assert.equal(seen.b.size, 15)
})
test('hands remain unchanged within a round and renew only after the sixth legal move', () => {
  let state = createGameState('stable')
  const initial = state.hands
  for (const pair of opening.slice(0, 5)) {
    state = move(state, pair)
    assert.deepEqual(state.hands, initial)
  }
  assert.equal(moveGame(state, 'a2','a3'), null)
  state = move(state, opening[5])
  assert.equal(state.round.currentRound, 2)
  assert.notDeepEqual(state.hands, initial)
  assert.deepEqual(state.hands, dealArtifacts('stable', 2))
  const roundTwo = state.hands
  state = move(state, opening[6])
  assert.deepEqual(state.hands, roundTwo)
})
test('undo and replay restore the same hands across a round boundary', () => {
  let state = createGameState('undo')
  const first = state.hands
  for (const pair of opening.slice(0, 6)) state = move(state, pair)
  const second = state.hands
  state = undoGame(state).state
  assert.equal(state.round.currentRound, 1)
  assert.deepEqual(state.hands, first)
  state = move(state, opening[5])
  assert.deepEqual(state.hands, second)
  state = undoGame(state).state
  // Even a different legal sixth move cannot be used to reroll a round's deal.
  state = move(state, ['a7','a6'])
  assert.deepEqual(state.hands, second)
})
test('restart creates a fresh seed, unique cards and initial counters', () => {
  const first = createGameState()
  const restarted = createGameState()
  assert.notEqual(first.seed, restarted.seed)
  assert.notDeepEqual(first.hands, restarted.hands)
  assert.equal(restarted.round.currentRound, 1)
  assert.equal(restarted.chess.history().length, 0)
})











