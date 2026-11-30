import { phaseAttacksKing } from './phase.ts'
import { Chess, type Color, type Move } from 'chess.js'
import { dealArtifacts } from './artifacts.ts'
import type { Promotion } from './types.ts'
import { candidateMoves, gamePositionKey, emptyArtifactBoard, simulateCandidate, simulateMove } from './artifactRules.ts'
import { applyArtifactPhaseAction, enterMovePhase, type ActionResult } from './artifactPhase.ts'
import { automaticDrawReason, hasArtifactContinuation } from './continuation.ts'
import { readRound } from './rounds.ts'
import { completeTurn } from './turn.ts'
import type { GameState } from './types.ts'
export type { GameState, RoundState } from './types.ts'
export { readRound, MOVES_PER_ROUND, MOVES_PER_PLAYER } from './rounds.ts'
export type GameEvent = { type: 'roundStarted'; round: number }
export type GameTransition = { state: GameState; events: GameEvent[] }
export type GameEndReason = 'resignation' | 'checkmate' | 'stalemate' | 'insufficient-material' | 'fifty-move' | 'threefold'
export function createGameState(seed: string = crypto.randomUUID()): GameState {
  const chess = new Chess()
  const state: GameState = { chess, round: readRound(chess, 0), seed, hands: dealArtifacts(seed, 1), artifacts: emptyArtifactBoard(),
    mimics: [], frozen: {}, frozenBy: {}, stasis: {}, stasisBy: {}, pieceOrigins: {}, completedMoves: 0, phase: 'artifact', actionLog: [], positions: [] }
  return { ...state, positions: [gamePositionKey(state)] }
}
export function gameStatus(state: GameState) {
  if (state.resignedBy) return {
    title: `${state.resignedBy === 'w' ? 'Black' : 'White'} wins`,
    description: `${state.resignedBy === 'w' ? 'White' : 'Black'} resigned.`,
    turn: state.chess.turn(), over: true, check: state.chess.isCheck(),
    winner: (state.resignedBy === 'w' ? 'b' : 'w') as Color, reason: 'resignation' as GameEndReason, continuation: false,
  }
  const player = state.chess.turn() === 'w' ? 'White' : 'Black'
  const check = state.chess.isCheck() || phaseAttacksKing(state.chess, state.artifacts, state.chess.turn())
  const canMove = candidateMoves(state).length > 0
  const draw = automaticDrawReason(state)
  const canUseArtifact = (!canMove || draw !== null) && hasArtifactContinuation(state)
  let description = check ? `${player} is in check. Protect your king.` : ''
  let title = `${player} to move`, over = false
  let winner: Color | null = null, reason: GameEndReason | null = null
  if (!canMove && !canUseArtifact) {
    over = true
    title = check ? `${player === 'White' ? 'Black' : 'White'} wins` : 'Draw'
    description = check ? 'Checkmate: no safe legal response.' : 'Stalemate: no legal moves.'
    winner = check ? (state.chess.turn() === 'w' ? 'b' : 'w') : null
    reason = check ? 'checkmate' : 'stalemate'
  } else if (draw && !canUseArtifact) {
    over = true; title = 'Draw'
    description = draw === 'insufficient-material' ? 'Insufficient material.' : draw === 'fifty-move' ? 'Fifty-move rule.' : 'Threefold repetition.'
    reason = draw
  } else if (canUseArtifact && !check) {
    description = 'Use an artifact to continue, or accept the result.'
  }
  // No chess move is available (or the position is drawn), but an artifact could change
  // that: the player either plays one or accepts the result (the Skip action).
  const continuation = !over && canUseArtifact
  return { title, description, turn: state.chess.turn(), over, check, winner, reason, continuation }
}
export function legalGameMoves(state: GameState, square: string) {
  return state.phase === 'move' && !gameStatus(state).over ? candidateMoves(state, square) : []
}
export function moveGame(state: GameState, from: string, to: string, promotion?: Promotion): GameTransition | null {
  if (state.phase !== 'move' || gameStatus(state).over) return null
  const move = candidateMoves(state, from).find(m => m.to === to && (!m.promotion || m.promotion === (promotion ?? 'q')))
  if (!move) return null
  const next = applyCandidateMove(state, move)!
  return { state: next, events: next.round.currentRound > state.round.currentRound ? [{ type: 'roundStarted', round: next.round.currentRound }] : [] }
}
// The shared move transition. Callers must pass a move from candidateMoves (or a
// subset such as candidateCaptures) for this Chess Move Phase state. Search uses it
// directly to avoid re-running whole-game adjudication for every node; it returns
// null if effect resolution rejects the move.
export function applyCandidateMove(state: GameState, move: Move): GameState | null {
  return completeMove(state, move, simulateCandidate(state, move))
}
// The same transition for a move from `moveProposals(state)` that has not been
// filtered yet: it resolves the move once and returns null if it is illegal. MCTS
// uses it to avoid resolving every candidate of every node it creates.
export function applyMoveProposal(state: GameState, move: Move): GameState | null {
  return completeMove(state, move, simulateMove(state, move))
}
function completeMove(state: GameState, move: Move, result: ReturnType<typeof simulateMove>): GameState | null {
  if (!result) return null
  const { actions, ...effects } = result
  return completeTurn(state, { ...state, ...effects, lastMove: move, actionLog: [...state.actionLog, ...actions] })
}
export function placeArtifact(state: GameState, player: Color, cardId: string, square: string): ActionResult {
  if (!state.hands[player].some(card => card.id === cardId)) return { state, error: 'That card is no longer in your hand.' }
  if (gameStatus(state).over) return { state, error: 'The game has ended.' }
  return applyArtifactPhaseAction(state, { type: 'place', player, cardId, square })
}
export function undoGame(state: GameState): GameTransition | null {
  return state.previous ? { state: state.previous, events: [] } : null
}
export type GameAction =
  | { type: 'move'; from: string; to: string; promotion?: Promotion }
  | { type: 'place'; player: Color; cardId: string; square: string }
  | { type: 'castle-seal'; player: Color; cardId: string }
  | { type: 'skip' }
  | { type: 'reverse'; square: string }
  | { type: 'resign'; player: Color }
  | { type: 'undo' }
  | { type: 'lock'; player: Color; cardId: string }
export function dispatchGame(state: GameState, action: GameAction): ActionResult {
  if (action.type === 'undo') return state.previous ? { state: state.previous, error: null } : { state, error: 'Nothing to undo.' }
  if (action.type === 'lock') {
    const card = state.hands[action.player].find(card => card.id === action.cardId)
    if (!card) return { state, error: 'That card is no longer in your hand.' }
    return { error: null, state: { ...state, hands: { ...state.hands, [action.player]: state.hands[action.player].map(c => c.id === card.id ? { ...c, locked: !c.locked } : c) }, previous: state } }
  }
  if (action.type === 'place') return placeArtifact(state, action.player, action.cardId, action.square)
  if (gameStatus(state).over) return { state, error: 'The game has ended.' }
  if (action.type === 'resign') return { error: null, state: { ...state, resignedBy: action.player, previous: state } }
  if (action.type === 'castle-seal' || action.type === 'skip' || action.type === 'reverse') return applyArtifactPhaseAction(state, action)
  // Moving during the Artifact Phase skips the card and makes the move, as one action:
  // if the move is refused, nothing changes (the phase stays open).
  const result = moveGame(state.phase === 'artifact' ? enterMovePhase(state) : state, action.from, action.to, action.promotion)
  return result ? { state: result.state, error: null } : { state, error: 'That move is blocked, frozen, or would leave your king unsafe.' }
}












