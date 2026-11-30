import { type Chess } from 'chess.js'
import type { RoundState } from './types.ts'

export const MOVES_PER_ROUND = 6
export const MOVES_PER_PLAYER = 3

export function readRound(chess: Chess, completedMoves = chess.history().length): RoundState {
  const movesWithinRound = completedMoves % MOVES_PER_ROUND
  return { currentRound: Math.floor(completedMoves / MOVES_PER_ROUND) + 1, movesWithinRound,
    movesRemaining: { w: MOVES_PER_PLAYER - Math.ceil(movesWithinRound / 2), b: MOVES_PER_PLAYER - Math.floor(movesWithinRound / 2) }, currentPlayer: chess.turn() }
}
