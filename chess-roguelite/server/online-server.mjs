// Game server for Online mode, on a local network or deployed to a public URL.
// It owns every room's real game state (src/online/rooms.ts), sends each player only
// their private view over Server-Sent Events, and serves the built app from dist/.
// No external services. Configuration is by environment variable (see readConfig).
//
//   npm run online   build the app, then start the server
//   npm start        start the server only: in production (the app must already be built),
//                    or beside `npm run dev -- --host`, which proxies /api to it
import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { networkInterfaces } from 'node:os'
import { extname, join, normalize, resolve, sep } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { gzipSync } from 'node:zlib'
import { RoomRegistry } from '../src/online/rooms.ts'
import { ONLINE_PROTOCOL } from '../src/online/protocol.ts'
import { RateLimiter } from '../src/online/rateLimit.ts'

const DIST = fileURLToPath(new URL('../dist/', import.meta.url))
const MAX_BODY = 16 * 1024
const HEARTBEAT_MS = 15_000 // below common proxy idle timeouts (30-60 s)
const IDLE_ROOM_MS = 30 * 60_000
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml',
  '.png': 'image/png', '.ico': 'image/x-icon', '.json': 'application/json', '.woff2': 'font/woff2', '.webp': 'image/webp', '.txt': 'text/plain; charset=utf-8' }
const COMPRESSIBLE = new Set(['.html', '.js', '.css', '.svg', '.json', '.txt'])
// The app is fully self-hosted: its scripts, styles, worker and API are same-origin.
// Inline styles are React style props; there are no inline scripts.
const CSP = ["default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'", "img-src 'self' data:", "font-src 'self'",
  "connect-src 'self'", "worker-src 'self'", "object-src 'none'", "base-uri 'self'", "form-action 'self'", "frame-ancestors 'none'"].join('; ')
const STATUS = { 'invalid-name': 400, invalid: 400, 'not-found': 404, full: 409, closed: 410, 'server-full': 503, 'not-playing': 409, 'not-your-turn': 409,
  'game-over': 409, 'unknown-card': 409, rejected: 422, 'too-fast': 429 }

/** Server settings from the environment. Invalid values fail fast at startup. */
export function readConfig(env = process.env) {
  const number = (name, fallback, min = 0) => {
    const value = env[name] === undefined || env[name] === '' ? fallback : Number(env[name])
    if (!Number.isInteger(value) || value < min) throw new Error(`${name} must be an integer ≥ ${min} (got ${env[name]})`)
    return value
  }
  let publicUrl = null
  if (env.PUBLIC_URL) {
    const url = new URL(env.PUBLIC_URL)
    if (url.protocol !== 'https:' && url.protocol !== 'http:') throw new Error('PUBLIC_URL must be an http(s) URL')
    publicUrl = url.origin
  }
  return {
    port: number('PORT', 8787, 1), host: env.HOST || '0.0.0.0', publicUrl,
    // Number of reverse proxies in front of the server (e.g. 1 on most hosting platforms).
    // Only then is X-Forwarded-For trusted for client IPs; otherwise it could be spoofed.
    trustProxy: number('TRUST_PROXY', 0),
    // LAN addresses are useful at home and must not leak from a public deployment.
    exposeLan: !publicUrl && env.SHOW_LAN_ADDRESSES !== '0',
    maxRooms: number('MAX_ROOMS', 2000, 1), maxStreams: number('MAX_STREAMS', 5000, 1), maxStreamsPerIp: number('MAX_STREAMS_PER_IP', 20, 1),
  }
}

/** IPv4 addresses other devices on the network can use to reach this computer. */
export function lanAddresses() {
  return Object.values(networkInterfaces()).flat().filter(net => net && net.family === 'IPv4' && !net.internal).map(net => net.address)
}

/** The client's address: the socket peer, or the hop added by the last trusted proxy. */
export function clientIp(request, trustProxy) {
  const remote = request.socket.remoteAddress ?? 'unknown'
  if (!trustProxy) return remote
  const chain = String(request.headers['x-forwarded-for'] ?? '').split(',').map(part => part.trim()).filter(Boolean)
  return chain[chain.length - trustProxy] ?? remote
}

function sendJson(response, status, body, headers = {}) {
  response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...headers })
  response.end(JSON.stringify(body))
}

async function readBody(request) {
  if (!/^application\/json\b/i.test(request.headers['content-type'] ?? '')) throw Object.assign(new Error('Expected JSON'), { status: 415 })
  let size = 0
  const chunks = []
  for await (const chunk of request) {
    size += chunk.length
    if (size > MAX_BODY) throw Object.assign(new Error('Body too large'), { status: 413 })
    chunks.push(chunk)
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}') } catch { throw Object.assign(new Error('Invalid JSON'), { status: 400 }) }
}

export function createOnlineServer({ staticDir = DIST, config: overrides = {}, registry, limits: limitOverrides = {} } = {}) {
  const config = { ...readConfig({}), ...overrides }
  const rooms = registry ?? new RoomRegistry({ maxRooms: config.maxRooms })
  // Generous for real players (a household or school may share one IP), tight for scripts.
  // Joining is limited hardest: it is the only way to probe for room codes.
  const limits = {
    create: new RateLimiter(10, 1 / 30), join: new RateLimiter(12, 1 / 5), command: new RateLimiter(40, 8),
    read: new RateLimiter(60, 2), stream: new RateLimiter(30, 1), ...limitOverrides,
  }
  const streams = new Set(), streamsByIp = new Map()
  const files = new Map() // path -> { mtime, body, gzip }
  const allowedHosts = request => new Set([request.headers.host, config.trustProxy ? String(request.headers['x-forwarded-host'] ?? '').split(',')[0].trim() : '',
    config.publicUrl ? new URL(config.publicUrl).host : ''].filter(Boolean))

  function securityHeaders(response) {
    response.setHeader('Content-Security-Policy', CSP)
    response.setHeader('X-Content-Type-Options', 'nosniff')
    response.setHeader('X-Frame-Options', 'DENY')
    // The event stream URL carries the player token; never send it on as a referrer.
    response.setHeader('Referrer-Policy', 'no-referrer')
    response.setHeader('Cross-Origin-Opener-Policy', 'same-origin')
    response.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')
    if (config.publicUrl?.startsWith('https:')) response.setHeader('Strict-Transport-Security', 'max-age=15552000')
  }

  function limited(response, limiter, ip) {
    if (limiter.take(ip)) return false
    sendJson(response, 429, { error: 'rate-limited' }, { 'Retry-After': String(Math.max(1, limiter.retryAfter(ip))) })
    return true
  }

  function events(request, response, ip, code, token) {
    if (streams.size >= config.maxStreams || (streamsByIp.get(ip) ?? 0) >= config.maxStreamsPerIp) return sendJson(response, 429, { error: 'rate-limited' }, { 'Retry-After': '10' })
    if (!rooms.snapshot(code, token)) return sendJson(response, 404, { error: 'not-found' })
    response.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store, no-transform', Connection: 'keep-alive', 'X-Accel-Buffering': 'no' })
    response.write('retry: 2000\n\n')
    streams.add(response)
    streamsByIp.set(ip, (streamsByIp.get(ip) ?? 0) + 1)
    const disconnect = rooms.connect(code, token, snapshot => response.write(`data: ${JSON.stringify(snapshot)}\n\n`))
    const heartbeat = setInterval(() => response.write(': ping\n\n'), HEARTBEAT_MS)
    request.on('close', () => {
      clearInterval(heartbeat); disconnect?.(); streams.delete(response)
      const count = (streamsByIp.get(ip) ?? 1) - 1
      if (count > 0) streamsByIp.set(ip, count); else streamsByIp.delete(ip)
    })
  }

  async function serveStatic(request, response, pathname) {
    const root = resolve(staticDir)
    let decoded
    try { decoded = decodeURIComponent(pathname) } catch { return sendJson(response, 400, { error: 'invalid' }) }
    let file = normalize(join(root, decoded))
    if (file !== root && !file.startsWith(root + sep)) return sendJson(response, 403, { error: 'forbidden' })
    let info
    try { info = await stat(file); if (info.isDirectory()) { file = join(file, 'index.html'); info = await stat(file) } } catch { file = join(root, 'index.html'); info = null }
    try {
      info ??= await stat(file)
      let cached = files.get(file)
      if (!cached || cached.mtime !== info.mtimeMs) {
        const body = await readFile(file)
        cached = { mtime: info.mtimeMs, body, gzip: COMPRESSIBLE.has(extname(file)) && body.length > 1024 ? gzipSync(body) : null }
        files.set(file, cached)
      }
      const gzip = cached.gzip && /\bgzip\b/.test(request.headers['accept-encoding'] ?? '')
      const body = gzip ? cached.gzip : cached.body
      response.writeHead(200, {
        'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream', 'Content-Length': body.length, Vary: 'Accept-Encoding',
        'Cache-Control': file.includes(`${sep}assets${sep}`) ? 'public, max-age=31536000, immutable' : 'no-cache',
        ...(gzip ? { 'Content-Encoding': 'gzip' } : {}),
      })
      response.end(request.method === 'HEAD' ? undefined : body)
    } catch {
      response.writeHead(503, { 'Content-Type': 'text/plain; charset=utf-8' })
      response.end('The app has not been built. Run `npm run build` first.')
    }
  }

  const server = createServer(async (request, response) => {
    securityHeaders(response)
    try {
      const url = new URL(request.url ?? '/', 'http://localhost')
      const parts = url.pathname.split('/').filter(Boolean)
      if (url.pathname === '/healthz') return sendJson(response, 200, { ok: true, rooms: rooms.size, streams: streams.size })
      if (parts[0] !== 'api') {
        if (request.method !== 'GET' && request.method !== 'HEAD') return sendJson(response, 405, { error: 'method' })
        return await serveStatic(request, response, url.pathname)
      }
      const ip = clientIp(request, config.trustProxy)
      // Browsers send Origin on cross-site POSTs: refuse other sites driving this API.
      if (request.method === 'POST' && request.headers.origin) {
        let host = ''
        try { host = new URL(request.headers.origin).host } catch { /* invalid origin */ }
        if (!allowedHosts(request).has(host)) return sendJson(response, 403, { error: 'forbidden' })
      }
      const route = `${request.method} ${parts.slice(1).map((part, index) => index === 1 ? ':code' : part).join('/')}`
      const code = parts[2], token = url.searchParams.get('token')
      const reply = (result, success = 200) => sendJson(response, result.error ? STATUS[result.error] ?? 400 : success, result.error ? { error: result.error } : result)
      switch (route) {
        case 'GET server': return sendJson(response, 200, { protocol: ONLINE_PROTOCOL, publicUrl: config.publicUrl, addresses: config.exposeLan ? lanAddresses() : [] })
        case 'POST rooms': {
          if (limited(response, limits.create, ip)) return
          return reply(rooms.host((await readBody(request)).name), 201)
        }
        case 'POST rooms/:code/join': {
          if (limited(response, limits.join, ip)) return
          return reply(rooms.join(code, (await readBody(request)).name))
        }
        case 'GET rooms/:code': {
          if (limited(response, limits.read, ip)) return
          const snapshot = rooms.snapshot(code, token)
          return snapshot ? sendJson(response, 200, snapshot) : sendJson(response, 404, { error: 'not-found' })
        }
        case 'GET rooms/:code/events': {
          if (limited(response, limits.stream, ip)) return
          return events(request, response, ip, code, token)
        }
        case 'POST rooms/:code/commands': {
          if (limited(response, limits.command, ip)) return
          const body = await readBody(request)
          return reply({ ...rooms.command(code, body.token, body.command), ok: true })
        }
        default: return sendJson(response, 404, { error: 'not-found' })
      }
    } catch (error) {
      if (!response.headersSent) sendJson(response, error?.status ?? 500, { error: error?.status ? 'invalid' : 'server' })
      if (!error?.status) console.error(error)
    }
  })
  // Keep idle connections open longer than typical load-balancer timeouts.
  server.keepAliveTimeout = 65_000
  server.headersTimeout = 66_000
  const sweeper = setInterval(() => { rooms.sweep(IDLE_ROOM_MS); for (const limiter of Object.values(limits)) limiter.prune() }, 60_000)
  sweeper.unref()
  server.on('close', () => clearInterval(sweeper))
  /** Ends every event stream so `close()` can finish (clients reconnect elsewhere). */
  server.endStreams = () => { for (const response of streams) response.end() }
  return server
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  let config
  try { config = readConfig() } catch (error) { console.error(`Invalid configuration: ${error.message}`); process.exit(1) }
  const server = createOnlineServer({ config })
  server.on('error', error => {
    console.error(error.code === 'EADDRINUSE' ? `Port ${config.port} is already in use. Set PORT to another number, e.g. PORT=8788.` : error)
    process.exit(1)
  })
  server.listen(config.port, config.host, () => {
    console.log(`\nCHESS online server running on port ${config.port}.\n`)
    if (config.publicUrl) console.log(`  Public URL:     ${config.publicUrl}`)
    console.log(`  This computer:  http://localhost:${config.port}`)
    if (config.exposeLan) for (const address of lanAddresses()) console.log(`  Local network:  http://${address}:${config.port}`)
    if (config.trustProxy) console.log(`  Trusting ${config.trustProxy} proxy hop(s) for client addresses.`)
    if (!config.publicUrl) console.log(`\nPlayers open an address above, choose Online, then host or join a room.\nOn a local network, allow Node.js through the firewall for private networks if needed.\n`)
  })
  // Graceful stop for deploys and restarts: refuse new requests, end streams, then exit.
  // Rooms live in memory, so games in progress end with this process.
  let stopping = false
  const stop = signal => {
    if (stopping) return
    stopping = true
    console.log(`${signal} received, shutting down.`)
    server.close(() => process.exit(0))
    server.endStreams()
    server.closeIdleConnections?.()
    setTimeout(() => process.exit(0), 5000).unref()
  }
  process.on('SIGTERM', () => stop('SIGTERM'))
  process.on('SIGINT', () => stop('SIGINT'))
}
