import { rescueDeath } from './rescue.ts'
import { Chess, type PieceSymbol, type Square } from 'chess.js'
import { artifactRoll, type ArtifactCard } from './artifacts.ts'
import type { ArtifactAction, GameState } from './types.ts'
/** One representative roll per distinct Gamble outcome, in `gambleOutcome`'s order
 * (deleted, then upgrades), with each outcome's probability under a uniform roll. */
export function gambleRolls(piece: PieceSymbol): readonly { roll: number; probability: number }[] {
  return piece === 'p'
    ? [{ roll: 0, probability: 0.6 }, { roll: 0.6, probability: 0.35 / 3 }, { roll: 0.75, probability: 0.35 / 3 }, { roll: 0.9, probability: 0.35 / 3 }, { roll: 0.99, probability: 0.05 }]
    : [{ roll: 0, probability: 0.7 }, { roll: 0.99, probability: 0.3 }]
}
export function gambleOutcome(piece: PieceSymbol, roll: number): PieceSymbol | null {
  if (piece === 'k' || piece === 'q') throw new Error('Gamble cannot target kings or queens.')
  if (piece !== 'p') return roll < 0.7 ? null : 'q'
  if (roll < 0.6) return null
  if (roll >= 0.95) return 'q'
  return (['n', 'b', 'r'] as const)[Math.min(2, Math.floor((roll - 0.6) / (0.35 / 3)))]
}
export function resolveGamble(state: GameState, card: ArtifactCard, square: Square, roll: number = artifactRoll(`${state.seed}:gamble:${card.id}`)) {
  const piece = state.chess.get(square)!
  // Stable per card instance: undo/replay or choosing another target cannot reroll.
  const upgrade = gambleOutcome(piece.type, roll)
  const chess = new Chess(state.chess.fen())
  const artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
  const frozen = { ...state.frozen }, stasis = { ...state.stasis }, pieceOrigins = { ...state.pieceOrigins }
  const frozenBy = { ...state.frozenBy }, stasisBy = { ...state.stasisBy }
  const phoenix = artifacts.pieces[square]?.definition.id === 'phoenix-mark'
  const rescueActions: ArtifactAction[] = []
  let message: string
  if (!upgrade && phoenix) {
    delete artifacts.pieces[square]
    message = `Gamble rolled deletion on ${square}, but Phoenix Mark saved the piece and was consumed.`
  } else {
    chess.remove(square)
    if (upgrade) {
      chess.put({ color: piece.color, type: upgrade }, square)
      const names: Partial<Record<PieceSymbol, string>> = { n: 'knight', b: 'bishop', r: 'rook', q: 'queen' }
      message = `Gamble upgraded the piece on ${square} to a ${names[upgrade]}.`
    } else {
      delete artifacts.pieces[square]; delete frozen[square]; delete frozenBy[square]; delete stasis[square]; delete stasisBy[square]; delete pieceOrigins[square]
      message = `Gamble deleted the piece on ${square}.`
      rescueDeath(chess, artifacts, piece, rescueActions)
    }
  }
  const fields = chess.fen().split(' '); fields[3] = '-'; fields[4] = '0'
  const action: ArtifactAction = { type: 'activated', artifactId: card.id, square, message }
  return { chess: new Chess(fields.join(' ')), artifacts, frozen, frozenBy, stasis, stasisBy, pieceOrigins, action, actions: [action, ...rescueActions] }
}


