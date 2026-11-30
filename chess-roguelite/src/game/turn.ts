import type { Color, Square } from 'chess.js'
import { refreshArtifacts, type ArtifactCard } from './artifacts.ts'
import { gamePositionKey } from './artifactRules.ts'
import { readRound } from './rounds.ts'
import type { ArtifactAction, GameState } from './types.ts'

// Effects resolve first. Chess moves and checking cards then spend exactly one
// player-turn, sharing counters, refresh, repetition and the atomic undo snapshot.
export function completeTurn(previous: GameState, finished: GameState): GameState {
  const completedMoves = previous.completedMoves + 1
  const round = readRound(finished.chess, completedMoves)
  // Lapse unused Reverse before any refresh, so a refresh refills the freed slot.
  const next = lapseReverse(finished, previous.chess.turn(), previous.completedMoves)
  const state: GameState = { ...next, completedMoves, round, phase: 'artifact',
    hands: round.currentRound > previous.round.currentRound ? refreshArtifacts(previous.seed, round.currentRound, next.hands) : next.hands,
    previous }
  return { ...state, positions: [...previous.positions, gamePositionKey(state)] }
}

// A placed Reverse may be activated only during its owner's next turn. When the
// actor completes a turn, their Reverse attachments from earlier turns lapse
// with their pending cards. A pending card whose attachment is gone (bearer
// captured or Cleared) is removed for either player.
function lapseReverse(state: GameState, actor: Color, turnStart: number): GameState {
  const pieces = { ...state.artifacts.pieces }
  const actions: ArtifactAction[] = []
  for (const [square, card] of Object.entries(pieces)) {
    if (card?.definition.id === 'reverse' && card.owner === actor && card.attachedAt < turnStart) {
      delete pieces[square as Square]
      actions.push({ type: 'expired', artifactId: card.id, square: square as Square, message: `Reverse on ${square} lapsed unused.` })
    }
  }
  const attached = new Set(Object.values(pieces).map(card => card?.id))
  const keep = (card: ArtifactCard) => !card.pending || attached.has(card.id)
  if (!actions.length && state.hands.w.every(keep) && state.hands.b.every(keep)) return state
  return { ...state, artifacts: { ...state.artifacts, pieces }, hands: { w: state.hands.w.filter(keep), b: state.hands.b.filter(keep) },
    actionLog: [...state.actionLog, ...actions] }
}
