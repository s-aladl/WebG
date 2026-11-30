import type { Color, Square } from 'chess.js'
import type { ArtifactCard, ArtifactHands } from './artifacts.ts'
import type { Chess, Move } from 'chess.js'
export type Promotion = 'q' | 'r' | 'b' | 'n'
export type PlacedArtifact = ArtifactCard & { attachedAt: number; armed?: boolean }
export type ArtifactBoard = { tiles: Partial<Record<Square, PlacedArtifact>>; pieces: Partial<Record<Square, PlacedArtifact>> }
export type ArtifactAction = { type: 'placed' | 'activated' | 'removed' | 'expired'; artifactId: string; square: Square; message: string }
export type RoundState = { currentRound: number; movesWithinRound: number; movesRemaining: Record<Color, number>; currentPlayer: Color }
export type GameState = {
  chess: Chess; round: RoundState; seed: string; hands: ArtifactHands
  phase: 'artifact' | 'move'; completedMoves: number
  mimics: readonly { id: string; owner: Color; a: Square; b: Square }[]
  artifacts: ArtifactBoard
  frozen: Partial<Record<Square, number>>
  frozenBy: Partial<Record<Square, Color>>
  stasis: Partial<Record<Square, number>>
  stasisBy: Partial<Record<Square, Color>>
  pieceOrigins: Partial<Record<Square, Square>>
  actionLog: readonly ArtifactAction[]
  positions: readonly string[]
  resignedBy?: Color
  lastMove?: Move
  previous?: GameState
}




