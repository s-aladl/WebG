import test from 'node:test'
import assert from 'node:assert/strict'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { createGameState, dispatchGame, moveGame } from '../../src/game/state.ts'
import { candidateMoves, placementError } from '../../src/game/artifactRules.ts'
import { visibleGameState, visibleHand, visibleActionMessages } from '../../src/game/visibility.ts'
const card = (name, owner) => ({ id: `private-${owner}-${name}`, owner, attachedAt: 0, definition: ARTIFACTS.find(a => a.id === name) })
test('hands expose only the viewing player cards; hidden cards contain no rarity, lock or name', () => {
  const state = createGameState('private-hands')
  state.hands.b = state.hands.b.map(c => ({ ...c, locked: true }))
  assert.deepEqual(visibleHand(state, 'b', 'w'), [null, null, null])
  assert.deepEqual(visibleHand(state, 'w', 'b'), [null, null, null])
  assert.deepEqual(visibleHand(state, 'w', 'w'), state.hands.w)
  assert.deepEqual(visibleHand(state, 'b', 'b'), state.hands.b)
})
test('placed artifacts, Mimic links, Freeze and Stasis markers follow caster ownership', () => {
  const state = createGameState('private-board')
  state.artifacts.tiles = { e3: card('mine', 'b'), d3: card('wall', 'w') }
  state.artifacts.pieces = { b1: card('phase', 'w'), b8: card('phoenix-mark', 'b') }
  state.mimics = [{ id: 'white-link', owner: 'w', a: 'a1', b: 'a8' }, { id: 'black-link', owner: 'b', a: 'h1', b: 'h8' }]
  state.frozen = { e2: 1, e7: 1 }; state.frozenBy = { e2: 'b', e7: 'w' }
  state.stasis = { g1: 2, g8: 2 }; state.stasisBy = { g1: 'b', g8: 'w' }
  const white = visibleGameState(state, 'w'), black = visibleGameState(state, 'b')
  assert.deepEqual(Object.keys(white.artifacts.tiles), ['d3'])
  assert.deepEqual(Object.keys(black.artifacts.tiles), ['e3'])
  assert.deepEqual(Object.keys(white.artifacts.pieces), ['b1'])
  assert.deepEqual(Object.keys(black.artifacts.pieces), ['b8'])
  assert.equal(white.mimics[0].id, 'white-link'); assert.equal(black.mimics[0].id, 'black-link')
  assert.deepEqual(white.frozen, { e7: 1 }); assert.deepEqual(black.frozen, { e2: 1 })
  assert.deepEqual(white.stasis, { g8: 2 }); assert.deepEqual(black.stasis, { g1: 2 })
  assert.equal(state.artifacts.tiles.e3.definition.name, 'Mine')
})
test('hidden artifacts do not reveal their locations through predictive target and move hints', () => {
  const state = createGameState('private-hints')
  state.phase = 'move'
  state.artifacts.tiles.e3 = card('wall', 'b')
  const view = visibleGameState(state, 'w')
  assert.ok(candidateMoves(view, 'e2').some(move => move.to === 'e4'))
  assert.equal(moveGame(state, 'e2', 'e4'), null)
  const placer = { ...state, phase: 'artifact' }
  assert.equal(placementError(visibleGameState(placer, 'w'), card('mine', 'w'), 'e3'), null)
  assert.ok(placementError(placer, card('mine', 'w'), 'e3'))
})
test('notifications show only actions from artifacts owned by the viewer', () => {
  const before = createGameState('private-messages')
  before.artifacts.tiles.e4 = card('mine', 'b')
  before.artifacts.pieces.e2 = card('phoenix-mark', 'w')
  before.phase = 'move'
  const after = moveGame(before, 'e2', 'e4').state
  const white = visibleActionMessages(before, after, 'w'), black = visibleActionMessages(before, after, 'b')
  assert.match(white, /Phoenix Mark/)
  assert.doesNotMatch(white, /Mine/)
  assert.match(white, /a hidden artifact/)
  // The owning player knows the cause, while the non-owning player must not learn the hidden mine.
  assert.doesNotMatch(black, /Phoenix Mark/)
  assert.match(black, /Mine/)
})
test('Stasis caster ownership survives a turn and clears with expiry', () => {
  let state = createGameState('owner-expiry')
  state.hands.w = [card('stasis', 'w')]
  state = dispatchGame(state, { type: 'place', player: 'w', cardId: state.hands.w[0].id, square: 'g8' }).state
  assert.equal(state.stasisBy.g8, 'w')
  state = moveGame(state, 'e2', 'e4').state
  assert.equal(visibleGameState(state, 'b').stasis.g8, undefined)
  assert.ok(visibleGameState(state, 'w').stasis.g8)
  state = dispatchGame(state, { type: 'skip' }).state
  state = moveGame(state, 'e7', 'e5').state
  assert.equal(state.stasisBy.g8, undefined)
})


test('Freeze keeps the trap caster as its owner after activation and Clear removes that ownership', () => {
  let state = createGameState('freeze-visibility')
  state.artifacts.tiles.e4 = card('freeze', 'b')
  state.phase = 'move'
  state = moveGame(state, 'e2', 'e4').state
  assert.equal(state.frozenBy.e4, 'b')
  assert.equal(visibleGameState(state, 'w').frozen.e4, undefined)
  assert.equal(visibleGameState(state, 'b').frozen.e4, 1)
  state.hands.b = [card('clear', 'b')]
  state = dispatchGame(state, { type: 'place', player: 'b', cardId: state.hands.b[0].id, square: 'e4' }).state
  assert.equal(state.frozen.e4, undefined)
  assert.equal(state.frozenBy.e4, undefined)
})
