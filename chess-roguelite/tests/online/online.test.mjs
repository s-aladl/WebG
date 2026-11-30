import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, writeFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { actionCatalogue } from '../../src/game/actions.ts'
import { createGameState, dispatchGame } from '../../src/game/state.ts'
import { visibleHand } from '../../src/game/visibility.ts'
import { cardAlias, hydrateView, projectView, resolveClientAction } from '../../src/online/protocol.ts'
import { RoomRegistry } from '../../src/online/rooms.ts'
import { createOnlineServer } from '../../server/online-server.mjs'

const SEED = 'online-test-seed'
const SECRET = 'room-secret'
function apply(state, action) {
  const result = dispatchGame(state, action)
  assert.equal(result.error, null, JSON.stringify(action))
  return result.state
}
// White places its first board-targeted card (any target), so it has a private effect.
function whitePlacesCard(state) {
  const entry = actionCatalogue(state).find(candidate => candidate.action.type === 'place')
  assert.ok(entry, 'seed deals White a placeable card')
  return { state: apply(state, entry.action), entry }
}
function counter() {
  let n = 0
  return () => `token-${++n}`
}

test('a player view carries no seed, no opponent cards and no opponent effects', () => {
  const { state: placed, entry } = whitePlacesCard(createGameState(SEED))
  const white = projectView(placed, 'w', SECRET), black = projectView(placed, 'b', SECRET)
  for (const view of [white, black]) {
    const json = JSON.stringify(view)
    assert.doesNotMatch(json, new RegExp(SEED), 'seed-bearing card ids never leave the server')
    assert.equal(view.opponentHandCount, placed.hands[view.seat === 'w' ? 'b' : 'w'].length)
  }
  // White sees its own placed artifact; Black sees nothing of it.
  const own = [...white.tiles, ...white.pieces]
  assert.ok(own.some(artifact => artifact.square === entry.action.square && artifact.owner === 'w'))
  assert.equal([...black.tiles, ...black.pieces].length, 0)
  // Black's view lists only Black's cards.
  assert.deepEqual(black.hand.map(card => card.artifactId), placed.hands.b.map(card => card.definition.id))
  assert.equal(black.hand.every(card => card.id === cardAlias(SECRET, placed.hands.b.find(real => real.definition.id === card.artifactId).id)), true)
  assert.notEqual(cardAlias(SECRET, placed.hands.b[0].id), cardAlias('other-room', placed.hands.b[0].id), 'aliases are per room')
})

test('a hydrated view renders like the real game for its owner', () => {
  let state = createGameState(SEED)
  state = apply(apply(state, { type: 'skip' }), { type: 'move', from: 'e2', to: 'e4' })
  const view = JSON.parse(JSON.stringify(projectView(state, 'b', SECRET))) // over the wire
  const hydrated = hydrateView(view)
  assert.equal(hydrated.chess.fen(), state.chess.fen())
  assert.equal(hydrated.phase, state.phase)
  assert.deepEqual(hydrated.round, state.round)
  assert.equal(hydrated.lastMove.from, 'e2')
  assert.equal(hydrated.lastMove.isKingsideCastle(), false, 'lastMove keeps Move methods for the animator')
  assert.deepEqual(visibleHand(hydrated, 'w', 'b'), state.hands.w.map(() => null))
  assert.deepEqual(visibleHand(hydrated, 'b', 'b').map(card => card.definition.id), state.hands.b.map(card => card.definition.id))
  assert.ok(hydrated.hands.w.every(card => card.id.startsWith('hidden:')), 'opponent cards are face-down placeholders')
})

test('client actions are validated, bound to the seat and mapped from aliases', () => {
  const state = createGameState(SEED)
  assert.equal(resolveClientAction(state, 'b', SECRET, { type: 'skip' }).error, 'not-your-turn')
  assert.equal(resolveClientAction(state, 'w', SECRET, null).error, 'invalid')
  assert.equal(resolveClientAction(state, 'w', SECRET, { type: 'undo' }).error, 'invalid', 'undo is not available online')
  assert.equal(resolveClientAction(state, 'w', SECRET, { type: 'move', from: 'e2', to: 'z9' }).error, 'invalid')
  assert.equal(resolveClientAction(state, 'w', SECRET, { type: 'move', from: 'e7', to: 'e8', promotion: 'k' }).error, 'invalid')
  assert.deepEqual(resolveClientAction(state, 'b', SECRET, { type: 'resign', player: 'w' }).action, { type: 'resign', player: 'b' }, 'resign is always for the sender')
  const card = state.hands.w[0]
  assert.equal(resolveClientAction(state, 'w', SECRET, { type: 'lock', cardId: card.id }).error, 'unknown-card', 'raw ids are not accepted')
  assert.deepEqual(resolveClientAction(state, 'w', SECRET, { type: 'lock', player: 'b', cardId: cardAlias(SECRET, card.id), extra: 1 }).action,
    { type: 'lock', player: 'w', cardId: card.id })
})

test('a room runs a game: join, turns, hidden notices, resignation, rematch with swapped colours', () => {
  const rooms = new RoomRegistry({ token: counter(), seed: () => SEED })
  assert.deepEqual(rooms.host('  '), { error: 'invalid-name' })
  const host = rooms.host('  Ana   Lima ')
  const inbox = { host: [], guest: [] }
  rooms.connect(host.code, host.token, snapshot => inbox.host.push(snapshot))
  assert.equal(inbox.host.at(-1).stage, 'waiting')
  assert.equal(inbox.host.at(-1).players.w, 'Ana Lima')
  assert.deepEqual(rooms.join('ZZZZZZ', 'Bo'), { error: 'not-found' })
  const guest = rooms.join(host.code.toLowerCase(), 'Bo')
  assert.ok(guest.token)
  assert.deepEqual(rooms.join(host.code, 'Cy'), { error: 'full' })
  rooms.connect(host.code, guest.token, snapshot => inbox.guest.push(snapshot))
  const hostView = inbox.host.at(-1), guestView = inbox.guest.at(-1)
  assert.equal(hostView.stage, 'playing')
  assert.equal(hostView.seat, 'w'); assert.equal(guestView.seat, 'b')
  assert.deepEqual(hostView.players, { w: 'Ana Lima', b: 'Bo' })
  assert.equal(hostView.opponentConnected, true)
  assert.equal(rooms.snapshot(host.code, 'forged-token'), null)

  // Black cannot act on White's turn; White plays a card using its alias.
  assert.equal(rooms.command(host.code, guest.token, { type: 'action', action: { type: 'skip' } }).error, 'not-your-turn')
  const state = createGameState(SEED)
  const { entry } = whitePlacesCard(state)
  const alias = hostView.view.hand.find(card => card.id === cardAlias('token-2', entry.action.cardId))?.id
  assert.ok(alias, 'host hand is aliased with the room secret')
  assert.equal(rooms.command(host.code, host.token, { type: 'action', action: { type: 'place', cardId: alias, square: entry.action.square } }).error, null)
  const afterHost = inbox.host.at(-1), afterGuest = inbox.guest.at(-1)
  assert.equal(afterHost.view.phase, afterGuest.view.phase)
  assert.equal([...afterGuest.view.tiles, ...afterGuest.view.pieces].length, 0, 'Black never sees White’s placement')
  if (afterGuest.notice) assert.doesNotMatch(afterGuest.notice.text, new RegExp(entry.action.cardId.split(':').at(-1), 'i'))
  assert.equal(rooms.command(host.code, host.token, { type: 'rematch' }).error, 'not-playing', 'no rematch mid-game')

  // Resignation ends the game for both; a rematch needs both players and swaps colours.
  assert.equal(rooms.command(host.code, guest.token, { type: 'action', action: { type: 'resign' } }).error, null)
  assert.equal(inbox.host.at(-1).view.status.over, true)
  assert.equal(inbox.host.at(-1).view.status.winner, 'w')
  assert.equal(rooms.command(host.code, host.token, { type: 'action', action: { type: 'skip' } }).error, 'game-over')
  rooms.command(host.code, host.token, { type: 'rematch' })
  assert.deepEqual(inbox.guest.at(-1).rematch, { you: false, opponent: true })
  rooms.command(host.code, guest.token, { type: 'rematch' })
  const rematchHost = inbox.host.at(-1)
  assert.equal(rematchHost.game, 2)
  assert.equal(rematchHost.seat, 'b')
  assert.deepEqual(rematchHost.players, { w: 'Bo', b: 'Ana Lima' })
  assert.equal(rematchHost.view.status.over, false)

  // Leaving closes the room for the other player; it is swept once nobody is connected.
  rooms.command(host.code, guest.token, { type: 'leave' })
  assert.equal(inbox.host.at(-1).stage, 'closed')
  assert.equal(inbox.host.at(-1).leftBy, 'w')
  assert.deepEqual(rooms.join(host.code, 'Di'), { error: 'closed' })
})

test('disconnects are visible to the opponent and idle rooms are swept', () => {
  let now = 0
  const rooms = new RoomRegistry({ now: () => now })
  const host = rooms.host('Ana')
  const guest = rooms.join(host.code, 'Bo')
  const seen = []
  rooms.connect(host.code, host.token, snapshot => seen.push(snapshot))
  const disconnect = rooms.connect(host.code, guest.token, () => {})
  assert.equal(seen.at(-1).opponentConnected, true)
  disconnect()
  assert.equal(seen.at(-1).opponentConnected, false)
  now = 10_000
  rooms.sweep(60_000)
  assert.equal(rooms.size, 1, 'a connected player keeps the room')
  const lonely = rooms.host('Cy')
  now = 100_000
  rooms.sweep(60_000)
  assert.equal(rooms.snapshot(lonely.code, lonely.token), null)
  // An unjoined host leaving deletes the room at once.
  const solo = rooms.host('Di')
  rooms.command(solo.code, solo.token, { type: 'leave' })
  assert.equal(rooms.snapshot(solo.code, solo.token), null)
})

test('the LAN server hosts, joins, streams private snapshots and applies moves over HTTP', async () => {
  const dist = await mkdtemp(join(tmpdir(), 'chess-online-'))
  await writeFile(join(dist, 'index.html'), '<!doctype html><title>CHESS</title>')
  const server = createOnlineServer({ staticDir: dist })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  const base = `http://127.0.0.1:${server.address().port}`
  const post = (path, body) => fetch(base + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const streams = []
  // Reads SSE frames from a streaming response into an array.
  function follow(code, token) {
    const frames = []
    const controller = new AbortController()
    streams.push(controller)
    const ready = fetch(`${base}/api/rooms/${code}/events?token=${token}`, { signal: controller.signal }).then(async response => {
      assert.equal(response.status, 200)
      assert.match(response.headers.get('content-type'), /text\/event-stream/)
      const decoder = new TextDecoder()
      let buffer = ''
      ;(async () => {
        try {
          for await (const chunk of response.body) {
            buffer += decoder.decode(chunk, { stream: true })
            let index
            while ((index = buffer.indexOf('\n\n')) >= 0) {
              const frame = buffer.slice(0, index); buffer = buffer.slice(index + 2)
              const data = frame.split('\n').filter(line => line.startsWith('data: ')).map(line => line.slice(6)).join('\n')
              if (data) frames.push(JSON.parse(data))
            }
          }
        } catch { /* aborted */ }
      })()
    })
    return { frames, ready }
  }
  const until = async (predicate, label) => {
    for (let i = 0; i < 200; i++) { if (predicate()) return; await new Promise(resolve => setTimeout(resolve, 10)) }
    assert.fail(`timed out waiting for ${label}`)
  }
  try {
    assert.match(await (await fetch(base + '/')).text(), /CHESS/)
    assert.match(await (await fetch(base + '/some/route')).text(), /CHESS/, 'unknown paths fall back to the app')
    assert.equal((await fetch(base + '/..%2f..%2fpackage.json')).status, 403, 'no path traversal out of dist')
    const info = await (await fetch(base + '/api/server')).json()
    assert.ok(Array.isArray(info.addresses))

    assert.equal((await post('/api/rooms', { name: '' })).status, 400)
    const hostResponse = await post('/api/rooms', { name: 'Ana' })
    assert.equal(hostResponse.status, 201)
    const host = await hostResponse.json()
    assert.equal((await fetch(`${base}/api/rooms/${host.code}/events?token=wrong`)).status, 404)
    const hostStream = follow(host.code, host.token)
    await hostStream.ready
    await until(() => hostStream.frames.at(-1)?.stage === 'waiting', 'lobby')

    assert.equal((await post('/api/rooms/ABCDEF/join', { name: 'Bo' })).status, 404)
    const guest = await (await post(`/api/rooms/${host.code}/join`, { name: 'Bo' })).json()
    const guestStream = follow(host.code, guest.token)
    await guestStream.ready
    await until(() => hostStream.frames.at(-1)?.stage === 'playing' && hostStream.frames.at(-1)?.opponentConnected, 'game start')
    assert.equal((await post(`/api/rooms/${host.code}/join`, { name: 'Cy' })).status, 409)

    const command = (token, action) => post(`/api/rooms/${host.code}/commands`, { token, command: { type: 'action', action } })
    assert.equal((await command(guest.token, { type: 'skip' })).status, 409, 'not Black’s turn')
    assert.equal((await command(host.token, { type: 'skip' })).status, 200)
    assert.equal((await command(host.token, { type: 'move', from: 'e2', to: 'e5' })).status, 422, 'illegal move rejected')
    assert.equal((await command(host.token, { type: 'move', from: 'e2', to: 'e4' })).status, 200)
    await until(() => guestStream.frames.at(-1)?.view?.status.turn === 'b', 'Black to move')
    const latest = guestStream.frames.at(-1)
    assert.equal(latest.view.lastMove.to, 'e4')
    assert.match(latest.view.fen, /4P3/)
    // Game seeds and tokens are UUIDs; neither may appear in any snapshot.
    for (const frame of [...hostStream.frames, ...guestStream.frames]) assert.doesNotMatch(JSON.stringify(frame), /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-/)
  } finally {
    for (const controller of streams) controller.abort()
    server.closeAllConnections?.()
    await new Promise(resolve => server.close(resolve))
    await rm(dist, { recursive: true, force: true })
  }
})

test('chat: cleaned text reaches both players, marked mine/theirs, rate limited and capped', async () => {
  const { cleanChat, CHAT_MAX_LENGTH } = await import('../../src/online/rooms.ts')
  assert.equal(cleanChat('  hi\n\tthere\u0000‮ '), 'hi there')
  assert.equal(cleanChat('   '), null)
  assert.equal(cleanChat(42), null)
  assert.equal([...cleanChat('♞'.repeat(500))].length, CHAT_MAX_LENGTH)

  let now = 0
  const rooms = new RoomRegistry({ now: () => now })
  const host = rooms.host('Ana')
  assert.equal(rooms.command(host.code, host.token, { type: 'chat', text: 'anyone?' }).error, 'not-playing', 'no chat before an opponent joins')
  const guest = rooms.join(host.code, 'Bo')
  const seen = { host: [], guest: [] }
  rooms.connect(host.code, host.token, snapshot => seen.host.push(snapshot))
  rooms.connect(host.code, guest.token, snapshot => seen.guest.push(snapshot))
  assert.equal(rooms.command(host.code, host.token, { type: 'chat', text: '  good luck  ' }).error, null)
  assert.equal(rooms.command(host.code, guest.token, { type: 'chat', text: '<b>you too</b>' }).error, null)
  assert.equal(rooms.command(host.code, guest.token, { type: 'chat', text: ' ' }).error, 'invalid')
  assert.deepEqual(seen.host.at(-1).chat.map(({ mine, name, text }) => ({ mine, name, text })),
    [{ mine: true, name: 'Ana', text: 'good luck' }, { mine: false, name: 'Bo', text: '<b>you too</b>' }])
  assert.deepEqual(seen.guest.at(-1).chat.map(message => message.mine), [false, true])
  assert.equal(JSON.stringify(seen.guest.at(-1).chat).includes('token'), false, 'chat entries carry no member tokens')

  // Six messages per five seconds per player, then a pause.
  for (let i = 0; i < 5; i++) assert.equal(rooms.command(host.code, host.token, { type: 'chat', text: `m${i}` }).error, null)
  assert.equal(rooms.command(host.code, host.token, { type: 'chat', text: 'spam' }).error, 'too-fast')
  now += 5000
  assert.equal(rooms.command(host.code, host.token, { type: 'chat', text: 'later' }).error, null)
  // History keeps the latest 50 and survives a rematch.
  for (let i = 0; i < 60; i++) { now += 1000; rooms.command(host.code, guest.token, { type: 'chat', text: `n${i}` }) }
  assert.equal(seen.host.at(-1).chat.length, 50)
  assert.equal(seen.host.at(-1).chat.at(-1).text, 'n59')
  rooms.command(host.code, guest.token, { type: 'action', action: { type: 'resign' } })
  rooms.command(host.code, host.token, { type: 'rematch' }); rooms.command(host.code, guest.token, { type: 'rematch' })
  assert.equal(seen.host.at(-1).game, 2)
  assert.equal(seen.host.at(-1).chat.length, 50)
  // No chat once a player has left.
  rooms.command(host.code, guest.token, { type: 'leave' })
  assert.equal(rooms.command(host.code, host.token, { type: 'chat', text: 'bye' }).error, 'not-playing')
})

test('chat over HTTP is answered with 429 when sent too fast', async () => {
  const server = createOnlineServer({ staticDir: tmpdir() })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  const base = `http://127.0.0.1:${server.address().port}`
  const post = (path, body) => fetch(base + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  try {
    const host = await (await post('/api/rooms', { name: 'Ana' })).json()
    await post(`/api/rooms/${host.code}/join`, { name: 'Bo' })
    const chat = text => post(`/api/rooms/${host.code}/commands`, { token: host.token, command: { type: 'chat', text } })
    const statuses = []
    for (let i = 0; i < 7; i++) statuses.push((await chat(`hello ${i}`)).status)
    assert.deepEqual(statuses, [200, 200, 200, 200, 200, 200, 429])
    const snapshot = await (await fetch(`${base}/api/rooms/${host.code}?token=${host.token}`)).json()
    assert.equal(snapshot.chat.length, 6)
  } finally {
    server.closeAllConnections?.()
    await new Promise(resolve => server.close(resolve))
  }
})
