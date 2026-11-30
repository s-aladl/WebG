import type { Chess, Color, Piece, Square } from 'chess.js'
import type { ArtifactAction, ArtifactBoard } from './types.ts'
export function rescueDeparture(board: ArtifactBoard, square: Square, color: Color, actions: ArtifactAction[]) {
  const flag = board.tiles[square]
  if (flag?.definition.id !== 'rescue-flag' || flag.owner !== color || flag.armed) return
  board.tiles[square] = { ...flag, armed: true }
  actions.push({ type: 'activated', artifactId: flag.id, square, message: `Rescue Flag on ${square} is armed.` })
}
export function rescueLanding(board: ArtifactBoard, square: Square, color: Color, actions: ArtifactAction[]) {
  const flag = board.tiles[square]
  if (flag?.definition.id !== 'rescue-flag' || flag.owner === color) return
  delete board.tiles[square]
  actions.push({ type: 'removed', artifactId: flag.id, square, message: `Enemy arrival destroyed Rescue Flag on ${square}.` })
}
// Deaths are processed in event order. Paused flags remain available for a later death.
export function rescueDeath(chess: Chess, board: ArtifactBoard, piece: Piece, actions: ArtifactAction[]) {
  if (piece.type === 'k') return
  const flags = Object.entries(board.tiles).filter(([, flag]) => flag?.definition.id === 'rescue-flag' && flag.armed && flag.owner === piece.color)
    .sort(([a, one], [b, two]) => one!.attachedAt - two!.attachedAt || a.localeCompare(b))
  for (const [key, flag] of flags) {
    const square = key as Square
    if (chess.get(square) || (piece.type === 'p' && (square[1] === '1' || square[1] === '8'))) continue
    if (!chess.put({ color: piece.color, type: piece.type }, square)) continue
    delete board.tiles[square]
    actions.push({ type: 'activated', artifactId: flag!.id, square, message: `Rescue Flag revived a ${piece.color === 'w' ? 'White' : 'Black'} piece on ${square}.` })
    return square
  }
}
