import type { Color, PieceSymbol, Square } from 'chess.js'
import { phaseAttacksKing } from '../../game/phase.ts'
import type { GameState } from '../../game/types.ts'

/** Evaluation feature contract. Changing names/order/meaning requires a new version. */
export const FEATURE_VERSION = 1
export const FEATURES = [
  'pawn', 'knight', 'bishop', 'rook', 'queen',
  'pawn_advance', 'passed_pawn', 'piece_centre', 'bishop_pair', 'rook_open_file',
  'king_shield', 'king_pressure', 'endgame_king', 'mating_net',
  'hanging_waiting', 'hanging_moving', 'in_check', 'tempo',
  'phoenix', 'attachments', 'traps', 'rescue', 'bomb_pressure', 'immobilized', 'walls', 'mimic',
] as const
export type FeatureName = typeof FEATURES[number]

export const PIECE_VALUE: Record<PieceSymbol, number> = { p: 1, n: 3, b: 3.25, r: 5, q: 9, k: 0 }
const MATERIAL_INDEX: Partial<Record<PieceSymbol, number>> = { p: 0, n: 1, b: 2, r: 3, q: 4 }
const file = (square: string) => square.charCodeAt(0) - 97
const rank = (square: string) => Number(square[1]) - 1
const centrality = (square: string) => 1 - (Math.abs(file(square) - 3.5) + Math.abs(rank(square) - 3.5) - 1) / 6
const distance = (a: string, b: string) => Math.max(Math.abs(file(a) - file(b)), Math.abs(rank(a) - rank(b)))

/**
 * Features from `viewer`'s perspective. Every feature is antisymmetric:
 * features(state, w) = -features(state, b), so negamax can evaluate either side.
 * Inputs are only what the state contains. Search states are rebuilt from a
 * private observation, so enemy hidden cards/effects are never present.
 */
export function features(state: GameState, viewer: Color): Float64Array {
  const out = new Float64Array(FEATURES.length)
  const chess = state.chess
  const toMove = chess.turn()
  const sideSign = (color: Color) => color === viewer ? 1 : -1
  const moverSign = sideSign(toMove)
  const pieces = chess.board().flat().filter(piece => piece !== null)
  const kings: Partial<Record<Color, Square>> = {}
  const pawnFiles: Record<Color, number[]> = { w: [], b: [] }
  let nonPawn = 0
  const bishops = { w: 0, b: 0 }
  for (const piece of pieces) {
    if (piece.type === 'k') kings[piece.color] = piece.square
    else if (piece.type === 'p') pawnFiles[piece.color].push(file(piece.square))
    else nonPawn += PIECE_VALUE[piece.type]
    if (piece.type === 'b') bishops[piece.color]++
  }
  const endgame = Math.max(0, Math.min(1, 1 - nonPawn / 40))
  let materialBalance = 0
  for (const piece of pieces) {
    const sign = sideSign(piece.color), enemy = piece.color === 'w' ? 'b' : 'w'
    const index = MATERIAL_INDEX[piece.type]
    if (index !== undefined) { out[index] += sign; materialBalance += sign * PIECE_VALUE[piece.type] }
    const advance = piece.color === 'w' ? rank(piece.square) - 1 : 6 - rank(piece.square)
    if (piece.type === 'p') {
      out[5] += sign * advance / 5
      const ahead = (r: number) => piece.color === 'w' ? r > rank(piece.square) : r < rank(piece.square)
      const blocked = pieces.some(other => other.type === 'p' && other.color === enemy && Math.abs(file(other.square) - file(piece.square)) <= 1 && ahead(rank(other.square)))
      if (!blocked) out[6] += sign * (0.5 + advance / 10)
    } else if (piece.type === 'n' || piece.type === 'b' || piece.type === 'q') out[7] += sign * centrality(piece.square)
    if (piece.type === 'r' && !pawnFiles[piece.color].includes(file(piece.square))) out[9] += sign
    const enemyKing = kings[enemy]
    if (enemyKing && piece.type !== 'p' && piece.type !== 'k' && distance(piece.square, enemyKing) <= 2) out[11] += sign * (1 - endgame)
    const ownKing = kings[piece.color]
    if (ownKing && piece.type === 'p' && distance(piece.square, ownKing) === 1) out[10] += sign * (1 - endgame)
  }
  out[8] = (bishops[viewer] >= 2 ? 1 : 0) - (bishops[viewer === 'w' ? 'b' : 'w'] >= 2 ? 1 : 0)
  const own = kings[viewer], other = kings[viewer === 'w' ? 'b' : 'w']
  if (own && other) {
    out[12] = endgame * (centrality(own) - centrality(other))
    // Drive a weaker king to the edge and bring kings together when clearly ahead.
    const leader = materialBalance >= 3 ? 1 : materialBalance <= -3 ? -1 : 0
    if (leader) out[13] = leader * endgame * ((1 - centrality(leader > 0 ? other : own)) + (1 - distance(own, other) / 7)) / 2
  }
  // Static exchange approximation: the largest likely loss for each side.
  const worstLoss = { w: 0, b: 0 }
  for (const piece of pieces) {
    if (piece.type === 'k') continue
    const enemy = piece.color === 'w' ? 'b' : 'w'
    const attackers = chess.attackers(piece.square, enemy)
    if (!attackers.length) continue
    const cheapest = Math.min(...attackers.map(square => { const type = chess.get(square)?.type; return type === 'k' ? 100 : PIECE_VALUE[type ?? 'q'] }))
    const defended = chess.attackers(piece.square, piece.color).length > 0
    const loss = defended ? Math.max(0, PIECE_VALUE[piece.type] - cheapest) : PIECE_VALUE[piece.type]
    worstLoss[piece.color] = Math.max(worstLoss[piece.color], loss)
  }
  const waiting = toMove === 'w' ? 'b' : 'w'
  out[14] = moverSign * worstLoss[waiting]
  out[15] = moverSign * worstLoss[toMove]
  out[16] = moverSign * (chess.isCheck() || phaseAttacksKing(chess, state.artifacts, toMove) ? 1 : 0)
  out[17] = moverSign
  for (const [square, card] of Object.entries(state.artifacts.pieces)) {
    if (!card) continue
    const sign = sideSign(card.owner), piece = chess.get(square as Square)
    if (card.definition.id === 'phoenix-mark') out[18] += sign * (piece ? Math.sqrt(PIECE_VALUE[piece.type]) : 0)
    else out[19] += sign
  }
  const urgency = 0.2 + 0.8 * ((state.completedMoves % 6) / 5)
  for (const [square, card] of Object.entries(state.artifacts.tiles)) {
    if (!card) continue
    const sign = sideSign(card.owner), id = card.definition.id, piece = chess.get(square as Square)
    if (id === 'mine' || id === 'freeze') out[20] += sign
    else if (id === 'rescue-flag') out[21] += sign * (card.armed ? 1 : 0.5)
    else if (id === 'wall') out[24] += sign
    else if (id === 'bomb' && piece && piece.type !== 'k' && piece.type !== 'q') out[22] += sign * urgency * PIECE_VALUE[piece.type] * (piece.color === card.owner ? -1 : 1)
  }
  for (const [square, owner] of [...Object.entries(state.frozenBy), ...Object.entries(state.stasisBy)]) {
    const piece = chess.get(square as Square)
    if (owner && piece && piece.color !== owner) out[23] += sideSign(owner) * PIECE_VALUE[piece.type]
  }
  for (const link of state.mimics) out[25] += sideSign(link.owner)
  return out
}
