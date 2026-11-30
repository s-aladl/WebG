import { Chess, type Square } from 'chess.js'
import { ARTIFACTS } from '../../game/artifacts.ts'
import { createGameState } from '../../game/state.ts'
import type { GameState } from '../../game/types.ts'
import type { Observation } from '../../simulation/protocol.ts'

/** Build a synthetic game state from a PRIVATE observation only: never from live
 * state, seeds or the exact oracle. Unknown enemy cards/effects are absent, so this
 * is an optimistic visible-world model, not a determinization of hidden state.
 * Synthetic seeds affect only this world's own Gamble/Hunger/refresh rolls.
 */
export function searchWorld(observation: Observation, world = 0): GameState {
  const seed = `search-world:${world}`
  const state = createGameState(seed)
  state.chess = new Chess(observation.fen)
  state.phase = observation.phase
  state.completedMoves = observation.completedTurns
  state.round = { currentRound: observation.currentRound, movesWithinRound: observation.completedTurns % 6,
    movesRemaining: { ...observation.movesRemaining }, currentPlayer: observation.toPlay }
  state.hands = { w: [], b: [] }
  state.hands[observation.viewer] = observation.hand.map(card => ({
    id: `${seed}:hand:${card.slot}`, owner: observation.viewer, locked: card.locked, pending: card.pending,
    definition: ARTIFACTS.find(definition => definition.id === card.artifactId)!,
  }))
  // A pending Reverse card and its board attachment are one card, as in the real game.
  const pendingReverse = state.hands[observation.viewer].find(card => card.pending && card.definition.id === 'reverse')
  for (const category of ['tiles', 'pieces'] as const) for (const artifact of observation.artifacts[category]) {
    const linked = category === 'pieces' && artifact.artifactId === 'reverse' && artifact.owner === observation.viewer ? pendingReverse?.id : undefined
    state.artifacts[category][artifact.square as Square] = {
      id: linked ?? `${seed}:${category}:${artifact.square}`, owner: artifact.owner,
      definition: ARTIFACTS.find(definition => definition.id === artifact.artifactId)!,
      // Exact placement age is private/unavailable; permit existing Reverse.
      attachedAt: Math.max(0, observation.completedTurns - 1), ...(artifact.armed !== undefined ? { armed: artifact.armed } : {}),
    }
  }
  for (const effect of observation.frozen) {
    state.frozen[effect.square as Square] = effect.untilRound
    state.frozenBy[effect.square as Square] = effect.owner
  }
  for (const effect of observation.stasis) {
    state.stasis[effect.square as Square] = observation.completedTurns + effect.remainingMoves
    state.stasisBy[effect.square as Square] = effect.owner
  }
  state.mimics = observation.mimics.map((link, index) => ({ ...link, a: link.a as Square, b: link.b as Square, id: `${seed}:mimic:${index}` }))
  state.pieceOrigins = Object.fromEntries(observation.origins.map(origin => [origin.square, origin.from]))
  state.positions = [] // historical repetition is unavailable, never copy privileged history
  return state
}
