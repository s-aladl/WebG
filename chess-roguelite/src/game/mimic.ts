import type { Square, Move } from 'chess.js'
import type { GameState } from './types.ts'
export const mirrorSquare = (square: Square): Square => `${square[0]}${9 - Number(square[1])}` as Square
export function mimicTargetError(state: GameState, square: Square, owner: 'w' | 'b') {
  const piece = state.chess.get(square), partner = state.chess.get(mirrorSquare(square))
  if (!piece || piece.color !== owner) return 'Choose one of your own pieces.'
  if (piece.type === 'k') return 'Kings cannot be linked by Mimic.'
  if (!partner || partner.color === owner || partner.type !== piece.type) return 'Mimic needs a matching enemy piece on the same file and opposite rank.'
  if (state.mimics.some(link => [link.a, link.b].includes(square) || [link.a, link.b].includes(mirrorSquare(square)))) return 'One of these pieces is already linked by Mimic.'
  return null
}
// Forced relocation is explicitly not a chess.js legal move: blockers, pins and friendly targets do not prevent it.
export function mirroredMove(state: GameState, from: Square, to: Square, original: Move): Move | null {
  const piece = state.chess.get(from), target = state.chess.get(to)
  if (!piece || piece.type === 'k' || target?.type === 'k') return null
  return { ...original, from, to, color: piece.color, piece: piece.type, captured: target?.type,
    promotion: piece.type === 'p' && (to[1] === '1' || to[1] === '8') ? original.promotion ?? 'q' : undefined,
    isEnPassant: () => false, isKingsideCastle: () => false, isQueensideCastle: () => false,
  } as Move
}
