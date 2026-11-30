import { Chess, Move, type Color, type Square } from 'chess.js'
import { ARTIFACTS, type ArtifactCard, type ArtifactId } from '../game/artifacts.ts'
import { createGameState, gameStatus, type GameAction } from '../game/state.ts'
import type { GameState, PlacedArtifact, Promotion, RoundState } from '../game/types.ts'
import { visibleGameState } from '../game/visibility.ts'

// Online play: the server keeps the only real GameState. Each player receives an
// explicit allowlisted view of it (like the AI observation): no seed, no opponent
// cards, no hidden enemy effects, no history. Card instance ids embed the seed, so
// they are replaced by per-room aliases that only the server can map back.
export const ONLINE_PROTOCOL = 1

export type OnlineStatus = { title: string; description: string; turn: Color; over: boolean; check: boolean; winner: Color | null; reason: string | null; continuation: boolean }
type MoveData = Pick<Move, 'color' | 'from' | 'to' | 'piece' | 'captured' | 'promotion' | 'flags' | 'san' | 'lan' | 'before' | 'after'>
type ViewPlaced = { square: string; id: string; artifactId: ArtifactId; owner: Color; attachedAt: number; armed?: boolean }

export type OnlineView = {
  seat: Color
  fen: string
  lastMove: MoveData | null
  phase: 'artifact' | 'move'
  completedMoves: number
  round: RoundState
  hand: { id: string; artifactId: ArtifactId; locked: boolean; pending: boolean }[]
  opponentHandCount: number
  tiles: ViewPlaced[]
  pieces: ViewPlaced[]
  frozen: { square: string; untilRound: number }[]
  stasis: { square: string; expiry: number }[]
  mimics: { id: string; a: string; b: string }[]
  origins: { square: string; from: string }[]
  resignedBy: Color | null
  status: OnlineStatus
}

const other = (color: Color): Color => color === 'w' ? 'b' : 'w'

/** Opaque, stable alias of a card instance id for one room (FNV-1a, two lanes). */
export function cardAlias(secret: string, id: string): string {
  const lane = (offset: number) => {
    let hash = 2166136261 ^ offset
    for (const char of `${secret}\u0000${id}`) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619)
    return (hash >>> 0).toString(16).padStart(8, '0')
  }
  return `k${lane(0)}${lane(0x9e3779b9)}`
}

/** The allowlisted private view of `state` for `seat`. Never send GameState itself. */
export function projectView(state: GameState, seat: Color, secret: string): OnlineView {
  const visible = visibleGameState(state, seat)
  const alias = (id: string) => cardAlias(secret, id)
  const placed = (category: 'tiles' | 'pieces') => Object.entries(visible.artifacts[category]).map(([square, card]) => ({
    square, id: alias(card!.id), artifactId: card!.definition.id, owner: card!.owner, attachedAt: card!.attachedAt,
    ...(card!.armed !== undefined ? { armed: card!.armed } : {}),
  }))
  const status = gameStatus(state)
  const last = state.lastMove
  return {
    seat, fen: state.chess.fen(),
    lastMove: last ? { color: last.color, from: last.from, to: last.to, piece: last.piece, captured: last.captured, promotion: last.promotion,
      flags: last.flags, san: last.san, lan: last.lan, before: last.before, after: last.after } : null,
    phase: state.phase, completedMoves: state.completedMoves,
    round: { ...state.round, movesRemaining: { ...state.round.movesRemaining } },
    hand: state.hands[seat].map(card => ({ id: alias(card.id), artifactId: card.definition.id, locked: !!card.locked, pending: !!card.pending })),
    opponentHandCount: state.hands[other(seat)].length,
    tiles: placed('tiles'), pieces: placed('pieces'),
    frozen: Object.entries(visible.frozen).map(([square, untilRound]) => ({ square, untilRound: untilRound! })),
    stasis: Object.entries(visible.stasis).map(([square, expiry]) => ({ square, expiry: expiry! })),
    mimics: visible.mimics.map(link => ({ id: alias(link.id), a: link.a, b: link.b })),
    // As in the AI observation: only the viewer's own pieces' origins.
    origins: Object.entries(state.pieceOrigins).filter(([square]) => state.chess.get(square as Square)?.color === seat).map(([square, from]) => ({ square, from: from! })),
    resignedBy: state.resignedBy ?? null,
    status: { title: status.title, description: status.description, turn: status.turn, over: status.over, check: status.check, winner: status.winner, reason: status.reason, continuation: status.continuation },
  }
}

const definition = (id: ArtifactId) => {
  const found = ARTIFACTS.find(artifact => artifact.id === id)
  if (!found) throw new Error(`Unknown artifact ${id}`)
  return found
}

/**
 * A render-only GameState built from a view, for the existing board and hand
 * components. It is an optimistic visible world (hidden enemy effects are absent),
 * so it must never decide outcomes: the server's `status` is authoritative.
 */
export function hydrateView(view: OnlineView): GameState {
  const seat = view.seat, opponent = other(seat)
  const state = createGameState('online-view')
  state.chess = new Chess(view.fen)
  state.phase = view.phase
  state.completedMoves = view.completedMoves
  state.round = { ...view.round, movesRemaining: { ...view.round.movesRemaining } }
  const own: ArtifactCard[] = view.hand.map(card => ({ id: card.id, owner: seat, definition: definition(card.artifactId),
    ...(card.locked ? { locked: true } : {}), ...(card.pending ? { pending: true } : {}) }))
  // The opponent's hand is only a count; these placeholders always render face down.
  const hidden: ArtifactCard[] = Array.from({ length: view.opponentHandCount }, (_, index) => ({ id: `hidden:${index}`, owner: opponent, definition: ARTIFACTS[0] }))
  state.hands = seat === 'w' ? { w: own, b: hidden } : { w: hidden, b: own }
  state.artifacts = { tiles: {}, pieces: {} }
  for (const category of ['tiles', 'pieces'] as const) for (const artifact of view[category]) {
    const card: PlacedArtifact = { id: artifact.id, owner: artifact.owner, definition: definition(artifact.artifactId), attachedAt: artifact.attachedAt,
      ...(artifact.armed !== undefined ? { armed: artifact.armed } : {}) }
    state.artifacts[category][artifact.square as Square] = card
  }
  state.frozen = {}; state.frozenBy = {}; state.stasis = {}; state.stasisBy = {}
  for (const effect of view.frozen) { state.frozen[effect.square as Square] = effect.untilRound; state.frozenBy[effect.square as Square] = seat }
  for (const effect of view.stasis) { state.stasis[effect.square as Square] = effect.expiry; state.stasisBy[effect.square as Square] = seat }
  state.mimics = view.mimics.map(link => ({ id: link.id, owner: seat, a: link.a as Square, b: link.b as Square }))
  state.pieceOrigins = Object.fromEntries(view.origins.map(origin => [origin.square, origin.from]))
  state.positions = []
  state.actionLog = []
  if (view.resignedBy) state.resignedBy = view.resignedBy
  if (view.lastMove) state.lastMove = Object.assign(Object.create(Move.prototype) as Move, view.lastMove)
  return state
}

export type ActionCheck = { action: GameAction; error: null } | { action: null; error: 'invalid' | 'not-your-turn' | 'game-over' | 'unknown-card' }
const SQUARE = /^[a-h][1-8]$/
const isSquare = (value: unknown): value is string => typeof value === 'string' && SQUARE.test(value)
const PROMOTIONS: readonly string[] = ['q', 'r', 'b', 'n']

/**
 * Turns an untrusted client message into an engine action for `seat`. Only the
 * fields of the allowlisted shapes are copied; the acting player is always the
 * seat (never taken from the client) and card aliases are mapped to real ids.
 */
export function resolveClientAction(state: GameState, seat: Color, secret: string, input: unknown): ActionCheck {
  const fail = (error: Exclude<ActionCheck['error'], null>): ActionCheck => ({ action: null, error })
  if (!input || typeof input !== 'object') return fail('invalid')
  const raw = input as Record<string, unknown>
  if (gameStatus(state).over) return fail('game-over')
  if (raw.type === 'resign') return { action: { type: 'resign', player: seat }, error: null }
  if (state.chess.turn() !== seat) return fail('not-your-turn')
  const card = () => typeof raw.cardId === 'string' ? state.hands[seat].find(owned => cardAlias(secret, owned.id) === raw.cardId)?.id ?? null : null
  switch (raw.type) {
    case 'skip': return { action: { type: 'skip' }, error: null }
    case 'move': {
      if (!isSquare(raw.from) || !isSquare(raw.to)) return fail('invalid')
      if (raw.promotion !== undefined && !PROMOTIONS.includes(raw.promotion as string)) return fail('invalid')
      return { action: { type: 'move', from: raw.from, to: raw.to, ...(raw.promotion ? { promotion: raw.promotion as Promotion } : {}) }, error: null }
    }
    case 'reverse': return isSquare(raw.square) ? { action: { type: 'reverse', square: raw.square }, error: null } : fail('invalid')
    case 'place': {
      if (!isSquare(raw.square)) return fail('invalid')
      const cardId = card()
      return cardId ? { action: { type: 'place', player: seat, cardId, square: raw.square }, error: null } : fail('unknown-card')
    }
    case 'castle-seal':
    case 'lock': {
      const cardId = card()
      return cardId ? { action: { type: raw.type, player: seat, cardId }, error: null } : fail('unknown-card')
    }
    default: return fail('invalid')
  }
}
