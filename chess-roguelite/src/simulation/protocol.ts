import type { Color, PieceSymbol } from 'chess.js'
import type { ArtifactId, Rarity } from '../game/artifacts.ts'

import type { ActionOption } from '../game/actions.ts'
export type { ActionOption } from '../game/actions.ts'
export type MatchResult = {
  terminal: boolean
  terminated: boolean
  truncated: boolean
  winner: Color | null
  reason: string | null
  rewards: Record<Color, number>
}
type VisibleArtifact = { square: string; artifactId: ArtifactId; owner: Color; armed?: boolean }

// Explicit allowlist: never serialize GameState, instance IDs, seeds, or snapshots.
export type Observation = {
  schemaVersion: 1
  viewer: Color
  toPlay: Color
  phase: 'artifact' | 'move'
  fen: string
  board: { square: string; type: PieceSymbol; color: Color }[]
  hand: { slot: number; artifactId: ArtifactId; name: string; type: 'Piece' | 'Square'; rarity: Rarity; locked: boolean; pending: boolean }[]
  opponentHandCount: number
  artifacts: { tiles: VisibleArtifact[]; pieces: VisibleArtifact[] }
  frozen: { square: string; owner: Color; untilRound: number }[]
  stasis: { square: string; owner: Color; remainingMoves: number }[]
  mimics: { a: string; b: string; owner: Color }[]
  origins: { square: string; from: string }[]
  currentRound: number
  completedTurns: number
  movesRemaining: Record<Color, number>
  check: boolean
  // Possible actions using ONLY visible effects, as in the human UI. An exact
  // legality oracle can reveal hidden constraints and is a separate trusted API.
  actionVisibility: 'visible-candidates'
  actionCandidates: ActionOption[]
  result: MatchResult
}
export type ActionRecord = {
  index: number
  player: Color
  phase: 'artifact' | 'move'
  action: ActionOption
  completedTurns: number
  round: number
  fen: string
}
export type MatchStatistics = {
  completedTurns: number
  actions: number
  invalidActions: number
  simulationErrors: number
  artifactUsage: Partial<Record<ArtifactId, number>>
  artifactActivations: Partial<Record<ArtifactId, number>>
}
export type StepResult = {
  accepted: boolean
  error: string | null
  result: MatchResult
  // No privileged state or events in step responses. Request the next player's
  // observation separately, so a response cannot reveal their hand to the actor.
  completedTurns: number
}
