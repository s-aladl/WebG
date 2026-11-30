import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { RateLimiter } from '../../src/online/rateLimit.ts'
import { inviteUrl, roomCodeFromSearch } from '../../src/session.ts'
import { clientIp, createOnlineServer, readConfig } from '../../server/online-server.mjs'

// Production hardening for a public deployment.

async function withServer(options, run) {
  const dist = await mkdtemp(join(tmpdir(), 'chess-deploy-'))
  await mkdir(join(dist, 'assets'))
  await writeFile(join(dist, 'index.html'), '<!doctype html><title>CHESS</title>')
  await writeFile(join(dist, 'assets', 'app.js'), `console.log(${JSON.stringify('x'.repeat(5000))})`)
  const server = createOnlineServer({ staticDir: dist, ...options })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  const base = `http://127.0.0.1:${server.address().port}`
  const post = (path, body, headers = {}) => fetch(base + path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) })
  try { await run({ base, post }) } finally {
    server.endStreams(); server.closeAllConnections?.()
    await new Promise(resolve => server.close(resolve))
    await rm(dist, { recursive: true, force: true })
  }
}

test('configuration comes from the environment and rejects bad values', () => {
  const defaults = readConfig({})
  assert.equal(defaults.port, 8787)
  assert.equal(defaults.trustProxy, 0)
  assert.equal(defaults.exposeLan, true)
  assert.equal(defaults.publicUrl, null)
  const deployed = readConfig({ PORT: '3000', PUBLIC_URL: 'https://chess.example.com/play/', TRUST_PROXY: '1', MAX_ROOMS: '50' })
  assert.equal(deployed.port, 3000)
  assert.equal(deployed.publicUrl, 'https://chess.example.com')
  assert.equal(deployed.exposeLan, false, 'a public deployment never lists LAN addresses')
  assert.equal(deployed.maxRooms, 50)
  assert.throws(() => readConfig({ PORT: 'abc' }), /PORT/)
  assert.throws(() => readConfig({ TRUST_PROXY: '-1' }), /TRUST_PROXY/)
  assert.throws(() => readConfig({ PUBLIC_URL: 'ftp://x' }), /PUBLIC_URL/)
})

test('client addresses trust X-Forwarded-For only for configured proxy hops', () => {
  const request = headers => ({ socket: { remoteAddress: '10.0.0.1' }, headers })
  assert.equal(clientIp(request({ 'x-forwarded-for': '1.2.3.4' }), 0), '10.0.0.1', 'ignored without a trusted proxy')
  assert.equal(clientIp(request({ 'x-forwarded-for': '1.2.3.4' }), 1), '1.2.3.4')
  assert.equal(clientIp(request({ 'x-forwarded-for': 'spoofed, 1.2.3.4' }), 1), '1.2.3.4', 'a client cannot prepend its way out')
  assert.equal(clientIp(request({ 'x-forwarded-for': 'client, cdn' }), 2), 'client')
  assert.equal(clientIp(request({}), 1), '10.0.0.1')
})

test('token buckets limit bursts, refill over time and prune idle clients', () => {
  let now = 0
  const limiter = new RateLimiter(3, 1, () => now)
  assert.deepEqual([1, 2, 3, 4].map(() => limiter.take('a')), [true, true, true, false])
  assert.equal(limiter.take('b'), true, 'clients are independent')
  assert.equal(limiter.retryAfter('a'), 1)
  now = 1000
  assert.equal(limiter.take('a'), true)
  assert.equal(limiter.take('a'), false)
  now = 10_000
  limiter.prune()
  assert.equal(limiter.size, 0)
})

test('invite links carry a normalized room code', () => {
  assert.equal(roomCodeFromSearch('?room=k7mp2q'), 'K7MP2Q')
  assert.equal(roomCodeFromSearch('?room=K7M-P2Q&x=1'), 'K7MP2Q')
  assert.equal(roomCodeFromSearch('?room=K0MP2Q'), null)
  assert.equal(roomCodeFromSearch(''), null)
  assert.equal(inviteUrl('https://chess.example.com/', 'K7MP2Q'), 'https://chess.example.com/?room=K7MP2Q')
})

test('every response carries security headers; health and server info are public-safe', async () => {
  await withServer({ config: { publicUrl: 'https://chess.example.com', exposeLan: false } }, async ({ base }) => {
    for (const path of ['/', '/api/server', '/healthz', '/api/nope']) {
      const response = await fetch(base + path)
      assert.match(response.headers.get('content-security-policy'), /default-src 'self'.*frame-ancestors 'none'/, path)
      assert.equal(response.headers.get('x-content-type-options'), 'nosniff', path)
      assert.equal(response.headers.get('referrer-policy'), 'no-referrer', path)
      assert.equal(response.headers.get('x-frame-options'), 'DENY', path)
      assert.match(response.headers.get('strict-transport-security'), /max-age=/, path)
    }
    assert.deepEqual(await (await fetch(base + '/healthz')).json(), { ok: true, rooms: 0, streams: 0 })
    assert.deepEqual(await (await fetch(base + '/api/server')).json(), { protocol: 1, publicUrl: 'https://chess.example.com', addresses: [] })
  })
})

test('static assets are gzipped when accepted, cached immutably and HEAD has no body', async () => {
  await withServer({}, async ({ base }) => {
    const zipped = await fetch(base + '/assets/app.js', { headers: { 'Accept-Encoding': 'gzip' } })
    // fetch decompresses transparently; check the header and size instead.
    assert.equal(zipped.headers.get('content-encoding'), 'gzip')
    assert.match(zipped.headers.get('cache-control'), /immutable/)
    assert.match(await zipped.text(), /^console\.log/)
    const raw = await new Promise((resolve, reject) => {
      import('node:http').then(({ get }) => get(base + '/assets/app.js', { headers: { 'Accept-Encoding': 'gzip' } }, response => {
        const chunks = []; response.on('data', chunk => chunks.push(chunk)); response.on('end', () => resolve(Buffer.concat(chunks))); response.on('error', reject)
      }))
    })
    assert.ok(raw.length < 1000, 'compressed on the wire')
    assert.match(gunzipSync(raw).toString(), /^console\.log/)
    const head = await fetch(base + '/', { method: 'HEAD' })
    assert.equal(head.status, 200)
    assert.equal(await head.text(), '')
    assert.equal((await fetch(base + '/%E0%A4%A')).status, 400, 'malformed paths are rejected, not crashed on')
  })
})

test('cross-site POSTs and non-JSON bodies are refused; same-origin and public-origin POSTs work', async () => {
  await withServer({ config: { publicUrl: 'https://chess.example.com' } }, async ({ base, post }) => {
    assert.equal((await post('/api/rooms', { name: 'Ana' }, { Origin: 'https://evil.example' })).status, 403)
    assert.equal((await post('/api/rooms', { name: 'Ana' }, { Origin: 'not a url' })).status, 403)
    assert.equal((await post('/api/rooms', { name: 'Ana' }, { Origin: base })).status, 201)
    assert.equal((await post('/api/rooms', { name: 'Ana' }, { Origin: 'https://chess.example.com' })).status, 201)
    assert.equal((await post('/api/rooms', { name: 'Ana' })).status, 201, 'non-browser clients send no Origin')
    const form = await fetch(base + '/api/rooms', { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: '{"name":"Ana"}' })
    assert.equal(form.status, 415, 'simple cross-site form posts cannot reach the JSON API')
  })
})

test('room-code guessing, room creation and streams are rate limited per client', async () => {
  await withServer({ config: { trustProxy: 1, maxStreamsPerIp: 2 } }, async ({ base, post }) => {
    const as = ip => ({ 'X-Forwarded-For': ip })
    const guesses = []
    for (let i = 0; i < 14; i++) guesses.push((await post('/api/rooms/ABCDEF/join', { name: 'Eve' }, as('203.0.113.7'))).status)
    assert.deepEqual(guesses.slice(0, 12), Array(12).fill(404))
    const blocked = await post('/api/rooms/ABCDEF/join', { name: 'Eve' }, as('203.0.113.7'))
    assert.equal(blocked.status, 429)
    assert.ok(Number(blocked.headers.get('retry-after')) >= 1)
    assert.equal((await post('/api/rooms/ABCDEF/join', { name: 'Eve' }, as('evil, 203.0.113.7'))).status, 429, 'prepending hops does not reset the limit')
    assert.equal((await post('/api/rooms/ABCDEF/join', { name: 'Ann' }, as('198.51.100.9'))).status, 404, 'other players are unaffected')

    const created = []
    for (let i = 0; i < 11; i++) created.push((await post('/api/rooms', { name: 'Spam' }, as('192.0.2.1'))).status)
    assert.deepEqual(created, [...Array(10).fill(201), 429])

    // Concurrent event streams per client are capped.
    const host = await (await post('/api/rooms', { name: 'Ana' }, as('192.0.2.50'))).json()
    const controllers = []
    const open = async () => {
      const controller = new AbortController(); controllers.push(controller)
      return (await fetch(`${base}/api/rooms/${host.code}/events?token=${host.token}`, { headers: as('192.0.2.50'), signal: controller.signal })).status
    }
    try {
      assert.deepEqual([await open(), await open(), await open()], [200, 200, 429])
    } finally { for (const controller of controllers) controller.abort() }
  })
})
