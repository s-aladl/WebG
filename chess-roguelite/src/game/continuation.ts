import { artifactPhaseActions, possibleArtifactPhaseResults } from './artifactPhase.ts'
import { candidateMoves, gamePositionKey, simulateMove } from './artifactRules.ts'
import type { GameState } from './types.ts'
import type { GameAction } from './state.ts'

export type DrawReason = 'insufficient-material' | 'fifty-move' | 'threefold'

export function automaticDrawReason(state: GameState): DrawReason | null {
  // Hunger can create a queen during an otherwise dead-material position.
  // Allow that actual capture to finish instead of ending between card and move.
  if (state.chess.isInsufficientMaterial() && !candidateMoves(state).some(move => {
    const next = simulateMove(state, move)
    return next && !next.chess.isInsufficientMaterial()
  })) return 'insufficient-material'
  if (Number(state.chess.fen().split(' ')[4]) >= 100) return 'fifty-move'
  const key = gamePositionKey(state)
  return state.positions.filter(position => position === key).length >= 3 ? 'threefold' : null
}

// Availability must not disclose Gamble's secret seeded outcome. Check every
// possible outcome using the same resolver; the real action still rolls once.
function possibleResults(state: GameState, action: GameAction): GameState[] {
  return possibleArtifactPhaseResults(state, action).flatMap(result => result.error ? [] : [result.state])
}

function continuationKey(state: GameState) {
  return JSON.stringify([state.chess.fen(), state.seed, state.phase, state.completedMoves, state.round.currentRound,
    state.hands, state.artifacts, state.mimics, state.frozen, state.frozenBy, state.stasis, state.stasisBy, state.pieceOrigins, state.positions])
}
const cache = new WeakMap<GameState, { key: string; result: boolean }>()

// Search only this player's Artifact Phase: any finite sequence of free Reverse
// activations, followed by an available chess move or a safe checking-card turn.
// Never search the opponent's cards after a checking action hands over the turn.
export function hasArtifactContinuation(state: GameState): boolean {
  if (state.phase !== 'artifact') return false
  const key = continuationKey(state), cached = cache.get(state)
  if (cached?.key === key) return cached.result
  const visited = new Set<string>()
  const search = (current: GameState): boolean => {
    if (current.chess.turn() !== state.chess.turn()) return automaticDrawReason(current) === null
    const signature = continuationKey(current)
    if (visited.has(signature)) return false
    visited.add(signature)
    if (!automaticDrawReason(current) && candidateMoves(current).length > 0) return true
    if (current.phase !== 'artifact') return false
    for (const action of artifactPhaseActions(current)) {
      if (action.type === 'skip') continue
      for (const next of possibleResults(current, action)) if (search(next)) return true
    }
    return false
  }
  const result = search(state)
  cache.set(state, { key, result })
  return result
}
