import test, { before, after } from 'node:test'
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { Chess } from 'chess.js'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, dispatchGame, gameStatus, readRound } from '../../src/game/state.ts'

let server
let LocalTurnGate
let TurnHandoff
before(async () => {
  server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'silent' })
  ;({ LocalTurnGate, TurnHandoff } = await server.ssrLoadModule('/src/ui/match/TurnHandoff.tsx'))
})
after(async () => { await server?.close() })

function apply(state, action) {
  const result = dispatchGame(state, action)
  assert.equal(result.error, null, JSON.stringify(action))
  return result.state
}
function move(state, from, to) {
  return apply(apply(state, { type: 'skip' }), { type: 'move', from, to })
}
function renderGate(state, acknowledgedTurn, mode = 'local') {
  let secretRenders = 0
  function PrivateGame() {
    secretRenders++
    return createElement('section', { 'data-private-game': true }, 'SECRET_HAND SECRET_BOARD_BADGE SECRET_TARGET')
  }
  const html = renderToStaticMarkup(createElement(LocalTurnGate, {
    mode, completedTurns: state.completedMoves, acknowledgedTurn, over: gameStatus(state).over,
    player: state.chess.turn(), name: state.chess.turn() === 'w' ? 'Ada' : 'Bryn', onStart: () => {},
  }, createElement(PrivateGame)))
  return { html, secretRenders }
}
function assertPrivate(result, name) {
  assert.equal(result.secretRenders, 0, 'private game components must not render before acknowledgement')
  assert.doesNotMatch(result.html, /SECRET_|data-private-game/)
  assert.match(result.html, /role="dialog"/)
  assert.match(result.html, /aria-modal="true"/)
  assert.match(result.html, /Pass the phone to/)
  assert.match(result.html, new RegExp(name))
  assert.match(result.html, /Start turn/)
}
function assertReady(result) {
  assert.equal(result.secretRenders, 1)
  assert.match(result.html, /SECRET_HAND SECRET_BOARD_BADGE SECRET_TARGET/)
  assert.doesNotMatch(result.html, /Pass the phone to/)
}

test('Local handoff never renders incoming private content until either player acknowledges their turn', () => {
  const initial = createGameState('local-handoff-opening')
  assertReady(renderGate(initial, 0))
  const blackTurn = move(initial, 'e2', 'e4')
  assert.equal(blackTurn.chess.turn(), 'b')
  assertPrivate(renderGate(blackTurn, 0), 'Bryn')
  assertReady(renderGate(blackTurn, 1))
  const whiteTurn = move(blackTurn, 'e7', 'e5')
  assert.equal(whiteTurn.chess.turn(), 'w')
  assertPrivate(renderGate(whiteTurn, 1), 'Ada')
  assertReady(renderGate(whiteTurn, 2))
})

test('checking artifact turns invoke the same private handoff for both colours', () => {
  for (const player of ['w', 'b']) {
    const state = createGameState(`checking-handoff-${player}`)
    state.chess = new Chess(player === 'w' ? 'k7/8/8/8/8/8/P7/R6K w - - 0 1' : 'r6k/p7/8/8/8/8/8/K7 b - - 0 1')
    state.completedMoves = player === 'w' ? 0 : 1
    state.round = readRound(state.chess, state.completedMoves)
    const card = { id: `handoff-phase-${player}`, owner: player, definition: ARTIFACTS.find(item => item.id === 'phase') }
    state.hands = { w: [], b: [] }; state.hands[player] = [card]
    state.positions = [gamePositionKey(state)]
    const next = apply(state, { type: 'place', player, cardId: card.id, square: player === 'w' ? 'a1' : 'a8' })
    assert.equal(next.completedMoves, state.completedMoves + 1)
    assert.equal(gameStatus(next).check, true)
    assertPrivate(renderGate(next, state.completedMoves), player === 'w' ? 'Bryn' : 'Ada')
    assertReady(renderGate(next, next.completedMoves))
  }
})

test('new-round card refresh stays hidden behind the Local handoff', () => {
  let state = createGameState('round-handoff')
  for (const [from, to] of [['e2', 'e4'], ['e7', 'e5'], ['g1', 'f3'], ['b8', 'c6'], ['f1', 'c4'], ['g8', 'f6']]) state = move(state, from, to)
  assert.equal(state.round.currentRound, 2)
  assert.equal(state.completedMoves, 6)
  assert.equal(state.hands.w.length, 3)
  assert.equal(state.hands.b.length, 3)
  assertPrivate(renderGate(state, 5), 'Ada')
  assertReady(renderGate(state, 6))
})

test('Skip, locks, nonchecking cards and free Reverse do not interrupt an acknowledged turn', () => {
  const initial = createGameState('same-player-handoff')
  const card = { id: 'handoff-phoenix', owner: 'w', definition: ARTIFACTS.find(item => item.id === 'phoenix-mark') }
  initial.hands.w = [card]
  for (const action of [
    { type: 'skip' },
    { type: 'lock', player: 'w', cardId: card.id },
    { type: 'place', player: 'w', cardId: card.id, square: 'e2' },
  ]) {
    const next = apply(initial, action)
    assert.equal(next.completedMoves, 0)
    assertReady(renderGate(next, 0))
  }
  const state = createGameState('free-reverse-handoff')
  state.chess = new Chess('7k/8/8/8/8/2N5/P7/K7 w - - 0 2')
  state.completedMoves = 2; state.round = readRound(state.chess, 2)
  state.artifacts.pieces.c3 = { id: 'handoff-reverse', owner: 'w', attachedAt: 0, definition: ARTIFACTS.find(item => item.id === 'reverse') }
  state.pieceOrigins.c3 = 'b1'; state.positions = [gamePositionKey(state)]
  const next = apply(state, { type: 'reverse', square: 'c3' })
  assert.equal(next.completedMoves, 2)
  assertReady(renderGate(next, 2))
})

test('finished matches bypass the handoff so the result remains accessible', () => {
  let state = createGameState('terminal-handoff')
  state.hands = { w: [], b: [] }
  for (const [from, to] of [['f2', 'f3'], ['e7', 'e5'], ['g2', 'g4'], ['d8', 'h4']]) state = move(state, from, to)
  assert.equal(gameStatus(state).reason, 'checkmate')
  assert.equal(state.completedMoves, 4)
  assertReady(renderGate(state, 3))
  const resigned = apply(createGameState('resigned-handoff'), { type: 'resign', player: 'w' })
  assertReady(renderGate(resigned, -1))
})

test('Online and Computer previews do not use the Local handoff', () => {
  const state = move(createGameState('preview-handoff'), 'e2', 'e4')
  for (const mode of ['online', 'computer']) assertReady(renderGate(state, 0, mode))
})

test('Escape cannot dismiss the privacy screen and Tab stays on Start turn', () => {
  let starts = 0, prevented = 0, stopped = 0, focused = 0
  const screen = TurnHandoff({ player: 'b', name: '<Bryn>', onStart: () => { starts++ } })
  const button = screen.props.children.props.children.find(child => child?.type === 'button')
  for (const key of ['Escape', 'Tab']) screen.props.onKeyDown({
    key,
    preventDefault: () => { prevented++ },
    stopPropagation: () => { stopped++ },
    currentTarget: { querySelector: selector => { assert.equal(selector, 'button'); return { focus: () => { focused++ } } } },
  })
  assert.equal(prevented, 2)
  assert.equal(stopped, 2)
  assert.equal(focused, 1)
  assert.equal(starts, 0)
  assert.equal(button.props.autoFocus, true)
  button.props.onClick()
  assert.equal(starts, 1)
  const html = renderToStaticMarkup(screen)
  assert.match(html, /&lt;Bryn&gt;/)
  assert.doesNotMatch(html, /<Bryn>/)
})
