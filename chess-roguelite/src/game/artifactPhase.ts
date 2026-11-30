import { Chess, SQUARES, type Color, type Square } from 'chess.js'
import type { ArtifactCard } from './artifacts.ts'
import { clearPieceEffects, finishTurnEffects, placementError, reversePiece, safeFor } from './artifactRules.ts'
import { gambleRolls, resolveGamble } from './gamble.ts'
import { mirrorSquare } from './mimic.ts'
import type { GameAction } from './state.ts'
import type { GameState, ArtifactAction } from './types.ts'
import { completeTurn } from './turn.ts'

export type ActionResult = { state: GameState; error: string | null }

// UI selection/cancellation does not change state. A target is committed with its card play.
export function playCardAction(card: ArtifactCard, square?: string): GameAction | null {
  if (card.definition.id === 'castle-seal') return { type: 'castle-seal', player: card.owner, cardId: card.id }
  return square ? { type: 'place', player: card.owner, cardId: card.id, square } : null
}

// The Skip transition, shared with search so it cannot drift from live play.
export function enterMovePhase(state: GameState): GameState {
  return { ...state, phase: 'move', previous: state }
}

/** Skip, every card play whose target passes `placementError`, and every Reverse
 * activation, before resolution. An action is legal exactly when
 * `applyArtifactPhaseAction` accepts it; `artifactPhaseActions` is that filter.
 * Search uses proposals to resolve only the actions it actually tries. */
export function artifactPhaseProposals(state: GameState): GameAction[] {
  if (state.phase !== 'artifact') return []
  const actions: GameAction[] = [{ type: 'skip' }]
  const player = state.chess.turn()
  for (const card of state.hands[player]) {
    if (card.definition.id === 'castle-seal') {
      actions.push(playCardAction(card)!)
    } else for (const square of SQUARES) {
      if (placementError(state, card, square) === null) actions.push(playCardAction(card, square)!)
    }
  }
  for (const square of Object.keys(state.artifacts.pieces).sort()) {
    if (reversePiece(state, square)) actions.push({ type: 'reverse', square })
  }
  return actions
}

// Deliberately independent of gameStatus: terminal viability can inspect the same actions.
export function artifactPhaseActions(state: GameState): GameAction[] {
  return artifactPhaseProposals(state).filter(action => action.type === 'skip' || applyArtifactPhaseAction(state, action).error === null)
}
function placeArtifact(state: GameState, player: Color, cardId: string, square: string, gambleRoll?: number): ActionResult {
  const card = state.hands[player].find(c => c.id === cardId)
  if (!card) return { state, error: 'That card is no longer in your hand.' }
  const error = placementError(state, card, square)
  if (error) return { state, error }
  if (card.definition.id === 'clear') {
    const target = square as Square
    const effects = clearPieceEffects(state, target)
    const action: ArtifactAction = { type: 'activated', artifactId: card.id, square: target, message: `Clear removed all attached effects from the piece on ${square}.` }
    return { error: null, state: { ...state, ...effects, phase: 'move', hands: { ...state.hands, [player]: state.hands[player].filter(c => c.id !== cardId) }, actionLog: [...state.actionLog, action], previous: state } }
  }
  if (card.definition.id === 'mimic') {
    const a = square as Square, b = mirrorSquare(a)
    const action: ArtifactAction = { type: 'activated', artifactId: card.id, square: a, message: `Mimic linked ${a} and ${b} until this round ends.` }
    return { error: null, state: { ...state, phase: 'move', mimics: [...state.mimics, { id: card.id, owner: player, a, b }], hands: { ...state.hands, [player]: state.hands[player].filter(c => c.id !== cardId) }, actionLog: [...state.actionLog, action], previous: state } }
  }
  if (card.definition.id === 'gamble') {
    const result = resolveGamble(state, card, square as Square, gambleRoll)
    return { error: null, state: { ...state, chess: result.chess, artifacts: result.artifacts, mimics: state.mimics.filter(link => result.chess.get(link.a) && result.chess.get(link.b) && !((link.a === square || link.b === square) && (result.action.message.includes('Phoenix') || result.action.message.includes('deleted')))), frozen: result.frozen, frozenBy: result.frozenBy, stasis: result.stasis, stasisBy: result.stasisBy, pieceOrigins: result.pieceOrigins,
      phase: 'move', hands: { ...state.hands, [player]: state.hands[player].filter(c => c.id !== cardId) }, actionLog: [...state.actionLog, ...result.actions], previous: state } }
  }
  if (card.definition.id === 'stasis') {
    const target = square as Square
    const action: ArtifactAction = { type: 'activated', artifactId: card.id, square: target, message: `Stasis stopped the piece on ${square} for the next enemy turn.` }
    return { error: null, state: { ...state, phase: 'move', hands: { ...state.hands, [player]: state.hands[player].filter(c => c.id !== cardId) }, stasis: { ...state.stasis, [target]: state.completedMoves + 2 }, stasisBy: { ...state.stasisBy, [target]: player }, actionLog: [...state.actionLog, action], previous: state } }
  }
  const target = square as Square, category = card.definition.type === 'Square' ? 'tiles' : 'pieces'
  const action: ArtifactAction = { type: 'placed', artifactId: card.id, square: target, message: `${player === 'w' ? 'White' : 'Black'} placed ${card.definition.name} on ${square}.` }
  // Reverse stays in hand (pending) so it can be activated next turn; other cards leave the hand.
  const hand = card.definition.id === 'reverse'
    ? state.hands[player].map(c => c.id === cardId ? { ...c, pending: true } : c)
    : state.hands[player].filter(c => c.id !== cardId)
  return { error: null, state: { ...state, phase: 'move', hands: { ...state.hands, [player]: hand },
    artifacts: { ...state.artifacts, [category]: { ...state.artifacts[category], [target]: { ...card, attachedAt: state.completedMoves } } }, actionLog: [...state.actionLog, action], previous: state } }
}

// The caller adjudicates match termination. This function owns artifact-phase validation
// and transitions, so live play and hypothetical viability do not duplicate rules.
function resolveArtifactPhaseAction(state: GameState, action: GameAction, gambleRoll?: number): ActionResult {
  if (action.type === 'place') return placeArtifact(state, action.player, action.cardId, action.square, gambleRoll)
  if (action.type === 'castle-seal') {
    if (state.phase !== 'artifact') return { state, error: 'Castle Seal must be played during the Artifact Phase.' }
    if (action.player !== state.chess.turn()) return { state, error: 'You can only play cards on your own turn.' }
    const card = state.hands[action.player].find(c => c.id === action.cardId && c.definition.id === 'castle-seal')
    if (!card) return { state, error: 'Castle Seal is not in your hand.' }
    const opponent = action.player === 'w' ? 'b' : 'w'
    const fields = state.chess.fen().split(' ')
    fields[2] = fields[2].replace(opponent === 'w' ? /[KQ]/g : /[kq]/g, '') || '-'
    const chess = new Chess(fields.join(' '))
    const king = chess.board().flat().find(piece => piece?.type === 'k' && piece.color === opponent)!
    const entry: ArtifactAction = { type: 'activated', artifactId: card.id, square: king.square, message: `Castle Seal removed ${opponent === 'w' ? 'White' : 'Black'} castling rights.` }
    return { error: null, state: { ...state, chess, phase: 'move', hands: { ...state.hands, [action.player]: state.hands[action.player].filter(c => c.id !== card.id) }, actionLog: [...state.actionLog, entry], previous: state } }
  }
  if (action.type === 'skip') return state.phase === 'artifact'
    ? { state: enterMovePhase(state), error: null }
    : { state, error: 'The Artifact Phase has already ended.' }
  if (action.type === 'reverse') {
    const result = reversePiece(state, action.square)
    if (!result) return { state, error: 'Reverse requires a later Artifact Phase, an unfrozen bearer, and an empty, safe previous square without a wall.' }
    // Free activation: the Artifact Phase continues, and the pending card leaves the hand.
    const owner = state.chess.turn()
    const hands = { ...state.hands, [owner]: state.hands[owner].filter(card => card.id !== result.action.artifactId) }
    return { error: null, state: { ...state, chess: result.chess, artifacts: result.artifacts, pieceOrigins: result.pieceOrigins, mimics: result.mimics, frozen: result.frozen, frozenBy: result.frozenBy, stasis: result.stasis, stasisBy: result.stasisBy, hands, phase: state.phase, actionLog: [...state.actionLog, ...result.actions], previous: state } }
  }
  return { state, error: 'That action is not an artifact-phase action.' }
}

function applyWithCheckHandoff(state: GameState, action: GameAction, gambleRoll?: number): ActionResult {
  const result = resolveArtifactPhaseAction(state, action, gambleRoll)
  if (result.error || action.type === 'skip') return result
  const actor = state.chess.turn(), opponent = actor === 'w' ? 'b' : 'w'
  const next = result.state
  // safeFor includes both ordinary attacks and Phase rays, independent of FEN's
  // side to move. Test before expiry: even a sixth-turn Phase check spends the turn.
  if (safeFor(next.chess, opponent, next.artifacts)) return result
  const fields = next.chess.fen().split(' ')
  fields[1] = opponent; fields[3] = '-'
  if (actor === 'b') fields[5] = String(Number(fields[5]) + 1)
  const finished = finishTurnEffects({ ...next, chess: new Chess(fields.join(' ')) })
  if (!finished || !safeFor(finished.chess, actor, finished.artifacts)) {
    return { state, error: 'That checking artifact would end your turn with your king unsafe.' }
  }
  const { actions, ...effects } = finished
  return { error: null, state: completeTurn(state, { ...next, ...effects, actionLog: [...next.actionLog, ...actions] }) }
}

// Hypothetical outcomes share validation/effects with actual play. Do not reveal
// Gamble's seeded roll through the presence or absence of a legal target.
export function possibleArtifactPhaseResults(state: GameState, action: GameAction): ActionResult[] {
  const card = action.type === 'place' ? state.hands[action.player].find(card => card.id === action.cardId) : undefined
  const rolls = card?.definition.id === 'gamble' && action.type === 'place'
    ? gambleRolls(state.chess.get(action.square as Square)?.type === 'p' ? 'p' : 'n').map(outcome => outcome.roll)
    : [undefined]
  return rolls.map(roll => applyWithCheckHandoff(state, action, roll))
}

export function applyArtifactPhaseAction(state: GameState, action: GameAction, gambleRoll?: number): ActionResult {
  const card = action.type === 'place' ? state.hands[action.player].find(card => card.id === action.cardId) : undefined
  if (card?.definition.id === 'gamble' && gambleRoll === undefined) {
    const invalid = possibleArtifactPhaseResults(state, action).find(result => result.error)
    if (invalid) return invalid
  }
  return applyWithCheckHandoff(state, action, gambleRoll)
}
