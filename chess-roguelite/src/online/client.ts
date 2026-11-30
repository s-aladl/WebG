import type { RoomCommand, RoomSnapshot } from './rooms.ts'

// Browser side of Online mode: talks to server/online-server.mjs on the same origin
// (in development Vite proxies /api to it).
export type OnlineTicket = { code: string; token: string }
export type ConnectionState = 'connecting' | 'open' | 'reconnecting' | 'gone'

const MESSAGES: Record<string, string> = {
  offline: 'Can’t reach the game server. Check your connection and try again.',
  'rate-limited': 'Too many attempts. Please wait a moment and try again.',
  'not-found': 'No room with that code. Check the code with your friend.',
  full: 'That room already has two players.',
  closed: 'That room has closed.',
  'invalid-name': 'Enter a name of up to 24 characters.',
  'server-full': 'The server has too many rooms open. Try again shortly.',
  'too-fast': 'You’re sending messages too quickly. Wait a moment.',
}
export class OnlineError extends Error {
  readonly code: string
  constructor(code: string) { super(MESSAGES[code] ?? 'Something went wrong. Please try again.'); this.code = code }
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, body === undefined ? { cache: 'no-store' } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  } catch { throw new OnlineError('offline') }
  const data = await response.json().catch(() => null) as (T & { error?: string }) | null
  // A dev server without the game server answers /api with HTML or a proxy error.
  if (!data) throw new OnlineError('offline')
  if (!response.ok || data.error) throw new OnlineError(data.error ?? 'server')
  return data
}

export const hostRoom = (name: string) => request<OnlineTicket>('/api/rooms', { name })
export const joinRoom = (code: string, name: string) => request<OnlineTicket>(`/api/rooms/${encodeURIComponent(code)}/join`, { name })
export const sendCommand = (ticket: OnlineTicket, command: RoomCommand) =>
  request<{ ok: true }>(`/api/rooms/${encodeURIComponent(ticket.code)}/commands`, { token: ticket.token, command })
/** Where friends can reach this server: its public URL if deployed, LAN addresses at home. */
export const serverInfo = () => request<{ publicUrl: string | null; addresses: string[] }>('/api/server')

/**
 * Follows a room's snapshots. EventSource retries dropped connections itself; if
 * it gives up, a plain request tells a restarted server (room gone) from a blip.
 */
export function followRoom(ticket: OnlineTicket, onSnapshot: (snapshot: RoomSnapshot) => void, onConnection: (state: ConnectionState) => void): () => void {
  const url = `/api/rooms/${encodeURIComponent(ticket.code)}`, query = `?token=${encodeURIComponent(ticket.token)}`
  let source: EventSource | null = null, retry: ReturnType<typeof setTimeout> | undefined, stopped = false
  const open = () => {
    source = new EventSource(`${url}/events${query}`)
    source.onopen = () => onConnection('open')
    source.onmessage = event => { try { onSnapshot(JSON.parse(event.data)) } catch { /* ignore a malformed frame */ } }
    source.onerror = () => {
      if (stopped) return
      onConnection('reconnecting')
      if (source?.readyState !== EventSource.CLOSED) return
      source = null
      request<RoomSnapshot>(`${url}${query}`)
        .then(() => { if (!stopped) retry = setTimeout(open, 1000) })
        .catch(error => {
          if (stopped) return
          if (error instanceof OnlineError && error.code === 'not-found') onConnection('gone')
          else retry = setTimeout(open, 2000)
        })
    }
  }
  onConnection('connecting')
  open()
  return () => { stopped = true; clearTimeout(retry); source?.close() }
}

// The ticket survives a page refresh in this tab (not shared with other tabs).
const TICKET_KEY = 'chess:online-ticket'
export function saveTicket(ticket: OnlineTicket | null) {
  try { if (ticket) sessionStorage.setItem(TICKET_KEY, JSON.stringify(ticket)); else sessionStorage.removeItem(TICKET_KEY) } catch { /* storage unavailable */ }
}
export function loadTicket(): OnlineTicket | null {
  try {
    const value = JSON.parse(sessionStorage.getItem(TICKET_KEY) ?? 'null')
    return value && typeof value.code === 'string' && typeof value.token === 'string' ? { code: value.code, token: value.token } : null
  } catch { return null }
}
