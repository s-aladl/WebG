import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { boardPieces, moveHints, planAnimation } from '../../src/ui/board/boardAnimation.ts'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, readRound } from '../../src/game/state.ts'

// Animation planning is presentation-only: it reads two engine states and must
// describe exactly what the engine did, for every special move and artifact.
const card = (id, owner = 'w', attachedAt = -1) => ({ id: `anim:${owner}:${id}`, owner, attachedAt, definition: ARTIFACTS.find(a => a.id === id) })
function setup(fen, hand = []) {
  const state = createGameState('animation')
  state.chess = new Chess(fen)
  state.completedMoves = state.chess.turn() === 'w' ? 0 : 1
  state.round = readRound(state.chess, state.completedMoves)
  state.hands = { w: hand.map(id => card(id, 'w')), b: hand.map(id => card(id, 'b')) }
  state.positions = [gamePositionKey(state)]
  return state
}
function act(state, action) {
  const result = dispatchGame(state, action)
  assert.equal(result.error, null, JSON.stringify(action))
  return result.state
}
// Skip the Artifact Phase, play the move, and plan exactly as the board does.
function plan(state, from, to, promotion, instant = false) {
  const moving = state.phase === 'artifact' ? act(state, { type: 'skip' }) : state
  const fen = moving.chess.fen()
  const after = act(moving, { type: 'move', from, to, ...(promotion ? { promotion } : {}) })
  assert.equal(moving.chess.fen(), fen, 'planning input is unchanged')
  const hints = moveHints(moving.lastMove, after.lastMove).map(hint => instant && hint.from === from ? { ...hint, instant } : hint)
  return planAnimation(boardPieces(moving.chess), boardPieces(after.chess), hints)
}
const slides = result => result.slides.map(slide => `${slide.piece}:${slide.from}-${slide.to}${slide.fadeAtEnd ? ':fade' : ''}`).sort()
const fades = result => result.fades.map(fade => `${fade.piece}@${fade.square}`).sort()

test('ordinary moves slide one piece; captures fade the victim', () => {
  const quiet = plan(createGameState('animation'), 'g1', 'f3')
  assert.deepEqual([slides(quiet), fades(quiet), quiet.appears], [['wN:g1-f3'], [], []])
  const capture = plan(setup('4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1'), 'e4', 'd5')
  assert.deepEqual([slides(capture), fades(capture), capture.appears], [['wP:e4-d5'], ['bQ@d5'], []])
})

test('castling slides king and rook together; en passant fades the passed pawn', () => {
  const castle = plan(setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1'), 'e1', 'g1')
  assert.deepEqual(slides(castle), ['wK:e1-g1', 'wR:h1-f1'])
  const long = plan(setup('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1'), 'e8', 'c8')
  assert.deepEqual(slides(long), ['bK:e8-c8', 'bR:a8-d8'])
  const passant = plan(setup('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1'), 'e5', 'd6')
  assert.deepEqual([slides(passant), fades(passant)], [['wP:e5-d6'], ['bP@d5']])
})

test('promotion keeps its mover, fades any capture and fades the new piece in', () => {
  const promote = plan(setup('1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1'), 'a7', 'b8', 'n')
  assert.deepEqual([slides(promote), fades(promote), promote.appears], [['wP:a7-b8'], ['bR@b8'], ['b8']])
})

test('Hunger upgrades keep the mover; a Mine death slides then fades', () => {
  const hungry = setup('4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1', ['hunger'])
  const fed = act(hungry, { type: 'place', player: 'w', cardId: hungry.hands.w[0].id, square: 'e4' })
  const upgrade = plan(fed, 'e4', 'd5')
  assert.equal(slides(upgrade)[0], 'wP:e4-d5')
  assert.deepEqual([fades(upgrade), upgrade.appears], [['bQ@d5'], ['d5']])
  const mined = setup('4k3/p7/8/8/8/8/4N2P/4K3 w - - 0 1')
  mined.artifacts.tiles.f4 = card('mine', 'b')
  const death = plan(mined, 'e2', 'f4')
  assert.deepEqual([slides(death), fades(death), death.appears], [['wN:e2-f4:fade'], [], []])
})

test('a Phoenix-blocked capture changes nothing on the board, so nothing animates', () => {
  const blocked = setup('4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1')
  blocked.artifacts.pieces.d5 = card('phoenix-mark', 'b')
  assert.deepEqual(plan(blocked, 'e4', 'd5'), { slides: [], fades: [], appears: [] })
})

test('Reverse and Mimic relocations slide every moved piece, simultaneously', () => {
  let state = setup('4k3/8/8/8/8/8/8/R3K3 w - - 0 1', ['reverse'])
  state = act(state, { type: 'place', player: 'w', cardId: state.hands.w[0].id, square: 'a1' })
  state = act(state, { type: 'move', from: 'a1', to: 'a4' })
  state = act(act(state, { type: 'skip' }), { type: 'move', from: 'e8', to: 'f8' })
  const before = boardPieces(state.chess)
  const reversed = act(state, { type: 'reverse', square: 'a4' })
  assert.deepEqual(slides(planAnimation(before, boardPieces(reversed.chess), moveHints(state.lastMove, reversed.lastMove))), ['wR:a4-a1'])
  const mirror = setup('1n5k/8/2p5/8/8/8/8/KN6 w - - 0 1', ['mimic'])
  const linked = act(mirror, { type: 'place', player: 'w', cardId: mirror.hands.w[0].id, square: 'b1' })
  const mimic = plan(linked, 'b1', 'c3')
  assert.deepEqual([slides(mimic), fades(mimic)], [['bN:b8-c6', 'wN:b1-c3'], ['bP@c6']])
})

test('Gamble changes in place cross-fade, deletions fade and Rescue revivals fade in', () => {
  const upgrade = planAnimation({ c2: 'wP', e1: 'wK' }, { c2: 'wQ', e1: 'wK' })
  assert.deepEqual([upgrade.slides, fades(upgrade), upgrade.appears], [[], ['wP@c2'], ['c2']])
  const deleted = planAnimation({ c2: 'wP', e1: 'wK' }, { e1: 'wK' })
  assert.deepEqual([fades(deleted), deleted.appears], [['wP@c2'], []])
  const revived = planAnimation({ e1: 'wK', d4: 'bQ' }, { e1: 'wK', d4: 'bQ', a1: 'wN' })
  assert.deepEqual([revived.slides, revived.appears], [[], ['a1']])
})

test('dragged moves do not slide again, and unhinted pairs match by shortest distance', () => {
  const dragged = plan(setup('4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1'), 'e4', 'd5', undefined, true)
  assert.deepEqual([slides(dragged), fades(dragged), dragged.appears], [[], ['bQ@d5'], []])
  const pairs = planAnimation({ a1: 'wR', h1: 'wR', e1: 'wK' }, { a3: 'wR', h4: 'wR', e1: 'wK' })
  assert.deepEqual(slides(pairs), ['wR:a1-a3', 'wR:h1-h4'])
})
