import type { Color } from 'chess.js'

// Session labels belong to the frontend, independent of rules and AI inputs.
// (The server image ships this file without src/ai, so it imports nothing from there.)
export type GameMode = 'local' | 'online' | 'computer'
export type PlayerNames = Record<Color, string>
export type MatchSetup = { mode: GameMode; players: PlayerNames }
export const MAX_NAME_LENGTH = 24
export const GAME_MODES = {
  local: { label: 'Local', icon: '♔ ♚', description: 'Share a board on the same device.' },
  online: { label: 'Online', icon: '◎', description: 'Play a friend anywhere with a room code or invite link.' },
  computer: { label: 'Computer', icon: '▣', description: 'Play White against the computer.' },
} satisfies Record<GameMode, { label: string; icon: string; description: string }>

export function defaultPlayerNames(mode: GameMode): PlayerNames {
  return { w: 'White Player', b: mode === 'computer' ? 'Computer' : 'Black Player' }
}

export function createMatchSetup(mode: GameMode, names: PlayerNames): MatchSetup {
  const defaults = defaultPlayerNames(mode)
  const name = (player: Color) => names[player].trim().replace(/\s+/g, ' ').slice(0, MAX_NAME_LENGTH) || defaults[player]
  return { mode, players: { w: name('w'), b: name('b') } }
}

// Online room codes, issued by the room server (src/online/rooms.ts). Six characters without
// look-alikes (0/O, 1/I) so codes are easy to read aloud and type.
export const ROOM_CODE_LENGTH = 6
const ROOM_CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'

export function createRoomCode(random: () => number = Math.random): string {
  return Array.from({ length: ROOM_CODE_LENGTH }, () => ROOM_CODE_ALPHABET[Math.floor(random() * ROOM_CODE_ALPHABET.length)]).join('')
}

/** Uppercase, drop spaces/dashes and other characters, cap at the code length. */
export function normalizeRoomCode(input: string): string {
  return input.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, ROOM_CODE_LENGTH)
}

export function isRoomCode(code: string): boolean {
  return code.length === ROOM_CODE_LENGTH && [...code].every(character => ROOM_CODE_ALPHABET.includes(character))
}

// Invite links: https://example.com/?room=K7MP2Q opens the join screen with the code.
export function roomCodeFromSearch(search: string): string | null {
  const value = new URLSearchParams(search).get('room')
  const code = value ? normalizeRoomCode(value) : ''
  return isRoomCode(code) ? code : null
}
export function inviteUrl(origin: string, code: string): string {
  return `${origin.replace(/\/+$/, '')}/?room=${code}`
}
