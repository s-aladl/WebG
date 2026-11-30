import test, { before, after } from 'node:test'
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createRoomCode, isRoomCode, normalizeRoomCode, ROOM_CODE_LENGTH } from '../../src/session.ts'

let server
let StartScreen
let render
before(async () => {
  server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'silent' })
  ;({ StartScreen, render } = await server.ssrLoadModule('/tests/support/render.ts'))
})
after(async () => { await server?.close() })

test('room codes are six unambiguous characters and typed codes are normalized', () => {
  let state = 0
  const codes = Array.from({ length: 200 }, () => createRoomCode(() => (state = (state * 9301 + 49297) % 233280) / 233280))
  for (const code of codes) {
    assert.equal(code.length, ROOM_CODE_LENGTH)
    assert.ok(isRoomCode(code), code)
    assert.doesNotMatch(code, /[01OI]/)
  }
  assert.equal(normalizeRoomCode(' k7m-p2q '), 'K7MP2Q')
  assert.equal(normalizeRoomCode('abcdefghij'), 'ABCDEF')
  assert.equal(isRoomCode('K7MP2Q'), true)
  assert.equal(isRoomCode('K7MP2'), false, 'too short')
  assert.equal(isRoomCode('K0MP2Q'), false, 'ambiguous zero')
})

test('online setup asks for one name, then offers host or join without starting a game', () => {
  const online = name => render(StartScreen, { initialSetup: { mode: 'online', players: { w: name, b: '' } }, onStart: () => {} })
  const empty = online('')
  assert.match(empty, /Play online\./)
  assert.match(empty, /Your name/)
  assert.doesNotMatch(empty, /Black player|White player/)
  assert.equal((empty.match(/class="online-choice"[^>]*disabled/g) ?? []).length, 2, 'both choices wait for a name')
  assert.match(empty, /Enter your name to host or join a room/)
  assert.doesNotMatch(empty, /Start game/)
  const named = online('Ana')
  assert.match(named, /value="Ana"/)
  assert.match(named, /Host a room/)
  assert.match(named, /Join a room/)
  assert.equal((named.match(/class="online-choice"[^>]*disabled/g) ?? []).length, 0)
  // Local and Computer setup are unchanged.
  const local = render(StartScreen, { initialSetup: { mode: 'local', players: { w: '', b: '' } }, onStart: () => {} })
  assert.match(local, /Start game/)
  assert.doesNotMatch(local, /Host a room/)
})

test('computer setup names the players and has no difficulty picker (one alpha-beta opponent)', () => {
  const computer = render(StartScreen, { initialSetup: { mode: 'computer', players: { w: '', b: '' } }, onStart: () => {} })
  assert.match(computer, /You \(White\)/)
  assert.match(computer, /Computer \(Black\)/)
  assert.match(computer, /Start game/)
  assert.doesNotMatch(computer, /Difficulty|type="radio"/)
})
