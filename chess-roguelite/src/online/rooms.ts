import type { Color } from 'chess.js'
import { createGameState, dispatchGame } from '../game/state.ts'
import type { GameState } from '../game/types.ts'
import { visibleActionMessages } from '../game/visibility.ts'
import { createRoomCode, isRoomCode, MAX_NAME_LENGTH, normalizeRoomCode, type PlayerNames } from '../session.ts'
import { ONLINE_PROTOCOL, projectView, resolveClientAction, type OnlineView } from './protocol.ts'

// Room bookkeeping for online play (transport-free; server/online-server.mjs adds HTTP).
// The host plays White in the first game; each rematch swaps colours.

export type RoomStage = 'waiting' | 'playing' | 'closed'
export type RoomSnapshot = {
  protocol: number
  code: string
  seat: Color
  players: PlayerNames
  stage: RoomStage
  /** Set when the room closed because a player left. */
  leftBy: Color | null
  opponentConnected: boolean
  rematch: { you: boolean; opponent: boolean }
  /** Increases whenever a new game starts in this room. */
  game: number
  view: OnlineView | null
  /** Outcome messages for this player's own artifacts from the latest action. */
  notice: { id: number; text: string } | null
  /** Recent chat, oldest first; `mine` marks this player's own messages. */
  chat: ChatMessage[]
}
export type ChatMessage = { id: number; mine: boolean; name: string; text: string; at: number }
export type RoomCommand = { type: 'action'; action: unknown } | { type: 'rematch' } | { type: 'leave' } | { type: 'chat'; text: string }
export type CommandError = 'not-found' | 'not-playing' | 'invalid' | 'not-your-turn' | 'game-over' | 'unknown-card' | 'rejected' | 'too-fast'
export type JoinError = 'invalid-name' | 'not-found' | 'full' | 'closed' | 'server-full'
type Listener = (snapshot: RoomSnapshot) => void
type Member = { name: string; token: string; color: Color; listeners: Set<Listener>; sent: number[] }
type Room = {
  code: string; secret: string; members: Member[]; state: GameState | null; game: number
  rematch: Set<Color>; leftBy: Color | null; notices: Partial<Record<Color, { id: number; text: string }>>; touched: number
  chat: { id: number; from: Member; text: string; at: number }[]
}
export type RegistryOptions = { random?: () => number; token?: () => string; seed?: () => string; now?: () => number; maxRooms?: number }

const other = (color: Color): Color => color === 'w' ? 'b' : 'w'
export const CHAT_MAX_LENGTH = 200
const CHAT_HISTORY = 50
const CHAT_BURST = { messages: 6, ms: 5000 }
/** Plain single-line text: control characters dropped, whitespace collapsed; null if empty. */
export function cleanChat(input: unknown): string | null {
  if (typeof input !== 'string') return null
  // eslint-disable-next-line no-control-regex
  const text = input.replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2066-\u2069]/g, ' ').replace(/\s+/g, ' ').trim()
  return text ? [...text].slice(0, CHAT_MAX_LENGTH).join('') : null
}
/** Collapse whitespace; null if empty or too long after trimming. */
export function cleanName(input: unknown): string | null {
  if (typeof input !== 'string') return null
  const name = input.trim().replace(/\s+/g, ' ')
  return name && name.length <= MAX_NAME_LENGTH ? name : null
}

export class RoomRegistry {
  readonly #rooms = new Map<string, Room>()
  readonly #random: () => number
  readonly #token: () => string
  readonly #seed: () => string
  readonly #now: () => number
  readonly #maxRooms: number
  #noticeId = 0
  #chatId = 0

  // Room codes address rooms, so they come from a cryptographic source by default.
  constructor({ random = () => crypto.getRandomValues(new Uint32Array(1))[0] / 2 ** 32, token = () => crypto.randomUUID(), seed = () => crypto.randomUUID(), now = Date.now, maxRooms = 500 }: RegistryOptions = {}) {
    this.#random = random; this.#token = token; this.#seed = seed; this.#now = now; this.#maxRooms = maxRooms
  }

  get size() { return this.#rooms.size }

  host(nameInput: unknown): { code: string; token: string } | { error: JoinError } {
    const name = cleanName(nameInput)
    if (!name) return { error: 'invalid-name' }
    if (this.#rooms.size >= this.#maxRooms) return { error: 'server-full' }
    let code = createRoomCode(this.#random)
    while (this.#rooms.has(code)) code = createRoomCode(this.#random)
    const member: Member = { name, token: this.#token(), color: 'w', listeners: new Set(), sent: [] }
    this.#rooms.set(code, { code, secret: this.#token(), members: [member], state: null, game: 0, rematch: new Set(), leftBy: null, notices: {}, touched: this.#now(), chat: [] })
    return { code, token: member.token }
  }

  join(codeInput: unknown, nameInput: unknown): { code: string; token: string } | { error: JoinError } {
    const name = cleanName(nameInput)
    if (!name) return { error: 'invalid-name' }
    const room = this.#room(codeInput)
    if (!room) return { error: 'not-found' }
    if (room.leftBy) return { error: 'closed' }
    if (room.members.length >= 2) return { error: 'full' }
    const member: Member = { name, token: this.#token(), color: other(room.members[0].color), listeners: new Set(), sent: [] }
    room.members.push(member)
    this.#startGame(room)
    this.#publish(room)
    return { code: room.code, token: member.token }
  }

  snapshot(codeInput: unknown, token: unknown): RoomSnapshot | null {
    const found = this.#member(codeInput, token)
    return found && this.#snapshot(found.room, found.member)
  }

  /** Subscribe a connection; the listener receives the current snapshot at once. */
  connect(codeInput: unknown, token: unknown, listener: Listener): (() => void) | null {
    const found = this.#member(codeInput, token)
    if (!found) return null
    const { room, member } = found
    member.listeners.add(listener)
    room.touched = this.#now()
    listener(this.#snapshot(room, member))
    this.#publish(room, member) // the opponent sees this player come online
    return () => {
      if (!member.listeners.delete(listener)) return
      room.touched = this.#now()
      this.#publish(room, member)
    }
  }

  command(codeInput: unknown, token: unknown, command: unknown): { error: CommandError | null } {
    const found = this.#member(codeInput, token)
    if (!found) return { error: 'not-found' }
    const { room, member } = found
    room.touched = this.#now()
    const input = command && typeof command === 'object' ? command as Record<string, unknown> : {}
    if (input.type === 'leave') {
      if (room.members.length < 2) this.#rooms.delete(room.code)
      else if (!room.leftBy) { room.leftBy = member.color; this.#publish(room) }
      return { error: null }
    }
    if (!room.state || room.leftBy) return { error: 'not-playing' }
    if (input.type === 'chat') {
      const text = cleanChat(input.text)
      if (!text) return { error: 'invalid' }
      const now = this.#now()
      member.sent = member.sent.filter(at => now - at < CHAT_BURST.ms)
      if (member.sent.length >= CHAT_BURST.messages) return { error: 'too-fast' }
      member.sent.push(now)
      room.chat = [...room.chat, { id: ++this.#chatId, from: member, text, at: now }].slice(-CHAT_HISTORY)
      this.#publish(room)
      return { error: null }
    }
    if (input.type === 'rematch') {
      if (!projectView(room.state, member.color, room.secret).status.over) return { error: 'not-playing' }
      room.rematch.add(member.color)
      if (room.rematch.size === 2) {
        for (const each of room.members) each.color = other(each.color)
        this.#startGame(room)
      }
      this.#publish(room)
      return { error: null }
    }
    if (input.type !== 'action') return { error: 'invalid' }
    const resolved = resolveClientAction(room.state, member.color, room.secret, input.action)
    if (resolved.error) return { error: resolved.error }
    const before = room.state
    const result = dispatchGame(before, resolved.action)
    if (result.error) return { error: 'rejected' }
    // Undo is not offered online, so earlier snapshots need not be kept.
    room.state = { ...result.state, previous: undefined }
    for (const color of ['w', 'b'] as const) {
      const text = visibleActionMessages(before, result.state, color)
      if (text) room.notices[color] = { id: ++this.#noticeId, text }
      else delete room.notices[color]
    }
    this.#publish(room)
    return { error: null }
  }

  /** Drop rooms nobody is connected to after `idleMs`, and closed rooms once empty. */
  sweep(idleMs: number) {
    const now = this.#now()
    for (const room of this.#rooms.values()) {
      const connected = room.members.some(member => member.listeners.size > 0)
      if (!connected && (room.leftBy || now - room.touched > idleMs)) this.#rooms.delete(room.code)
    }
  }

  #room(codeInput: unknown) {
    const code = typeof codeInput === 'string' ? normalizeRoomCode(codeInput) : ''
    return isRoomCode(code) ? this.#rooms.get(code) ?? null : null
  }
  #member(codeInput: unknown, token: unknown) {
    const room = this.#room(codeInput)
    const member = room && typeof token === 'string' ? room.members.find(each => each.token === token) : undefined
    return room && member ? { room, member } : null
  }
  #startGame(room: Room) {
    room.state = createGameState(this.#seed())
    room.game++
    room.rematch.clear()
    room.notices = {}
  }
  #snapshot(room: Room, member: Member): RoomSnapshot {
    const opponent = room.members.find(each => each !== member)
    const players = { w: '', b: '' } as PlayerNames
    for (const each of room.members) players[each.color] = each.name
    return {
      protocol: ONLINE_PROTOCOL, code: room.code, seat: member.color, players,
      stage: room.leftBy ? 'closed' : room.state ? 'playing' : 'waiting', leftBy: room.leftBy,
      opponentConnected: !!opponent && opponent.listeners.size > 0,
      rematch: { you: room.rematch.has(member.color), opponent: !!opponent && room.rematch.has(opponent.color) },
      game: room.game, view: room.state ? projectView(room.state, member.color, room.secret) : null,
      notice: room.notices[member.color] ?? null,
      chat: room.chat.map(message => ({ id: message.id, mine: message.from === member, name: message.from.name, text: message.text, at: message.at })),
    }
  }
  #publish(room: Room, except?: Member) {
    for (const member of room.members) {
      if (member === except || !member.listeners.size) continue
      const snapshot = this.#snapshot(room, member)
      for (const listener of member.listeners) listener(snapshot)
    }
  }
}
