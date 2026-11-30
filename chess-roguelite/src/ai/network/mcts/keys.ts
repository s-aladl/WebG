import type { Color, Square } from 'chess.js'
import { phaseAttacksKing } from '../../../game/phase.ts'
import type { GameState } from '../../../game/types.ts'
import type { ActionOption } from '../../../simulation/protocol.ts'

/**
 * Information-set keys. Each key is a function of exactly what one player can
 * observe (the fields of `privateObservation`), so search statistics keyed by it
 * can never depend on the other player's hidden cards or effects.
 */

/** Check as shown to both players: standard attacks plus Phase rays on the side to move. */
export const inCheck = (state: GameState) => state.chess.isCheck() || phaseAttacksKing(state.chess, state.artifacts, state.chess.turn())

/** What both players observe: board and FEN counters, phase, turn count, hand sizes, check. */
export function publicKey(state: GameState, check = inCheck(state)): string {
  return `${state.chess.fen()}|${state.phase}|${state.completedMoves}|${state.hands.w.length}|${state.hands.b.length}|${check ? 1 : 0}`
}

function ownedEntries<T>(map: Partial<Record<Square, T>>, keep: (value: T, square: Square) => string | null): string {
  const out: string[] = []
  for (const square in map) {
    const value = map[square as Square]
    if (value === undefined) continue
    const item = keep(value, square as Square)
    if (item !== null) out.push(item)
  }
  return out.sort().join(',')
}

/** `viewer`'s private additions to the public key: own hand (slot order), own placed
 * artifacts, own Freeze/Stasis/Mimic effects and own pieces' previous squares. */
export function privatePart(state: GameState, viewer: Color): string {
  let hand = ''
  for (const card of state.hands[viewer]) hand += `${card.definition.id}${card.locked ? 'L' : ''}${card.pending ? 'P' : ''},`
  const tiles = ownedEntries(state.artifacts.tiles, (card, square) => card.owner === viewer ? `${square}${card.definition.id}${card.armed ? 'A' : ''}` : null)
  const pieces = ownedEntries(state.artifacts.pieces, (card, square) => card.owner === viewer ? `${square}${card.definition.id}${card.armed ? 'A' : ''}` : null)
  const frozen = ownedEntries(state.frozen, (until, square) => state.frozenBy[square] === viewer ? `${square}${until}` : null)
  const stasis = ownedEntries(state.stasis, (expiry, square) => state.stasisBy[square] === viewer ? `${square}${expiry - state.completedMoves}` : null)
  const mimics = state.mimics.filter(link => link.owner === viewer).map(link => `${link.a}${link.b}`).sort().join(',')
  const origins = ownedEntries(state.pieceOrigins, (from, square) => state.chess.get(square)?.color === viewer ? `${square}${from}` : null)
  return `${hand}#${tiles}#${pieces}#${frozen}#${stasis}#${mimics}#${origins}`
}

/** Everything `viewer` observes (the information set of a private observation snapshot). */
export function privateKey(state: GameState, viewer: Color, check = inCheck(state)): string {
  return `${publicKey(state, check)}#${privatePart(state, viewer)}`
}

/** Full-information key (both players' private parts), for perfect-information search. */
export function fullKey(state: GameState, check = inCheck(state)): string {
  return `${publicKey(state, check)}#${privatePart(state, 'w')}#${privatePart(state, 'b')}`
}

/** Slot-free action key: the same card play keeps its key whatever hand slot holds it. */
export function edgeKey(option: ActionOption): string {
  return `${option.kind}:${option.artifactId ?? ''}:${option.from ?? ''}:${option.to ?? ''}:${option.target ?? ''}:${option.promotion ?? ''}`
}
