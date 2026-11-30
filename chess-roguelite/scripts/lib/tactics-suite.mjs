// Tactical test positions (tests/fixtures/tactics.json): build each as a trusted
// scenario, ask an agent for its choice from the private observation, and check it
// against the accepted or forbidden actions.
import { readFileSync } from 'node:fs'
import { Chess } from 'chess.js'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { gamePositionKey } from '../../src/game/artifactRules.ts'
import { createGameState, readRound } from '../../src/game/state.ts'
import { HeadlessGame } from '../../src/simulation/environment.ts'

export const tacticalPositions = () => JSON.parse(readFileSync(new URL('../../tests/fixtures/tactics.json', import.meta.url), 'utf8')).positions

export function scenario(position) {
  const state = createGameState(`tactics:${position.id}`)
  state.chess = new Chess(position.fen)
  const turn = state.chess.turn(), other = turn === 'w' ? 'b' : 'w'
  state.completedMoves = position.completedTurns ?? (turn === 'w' ? 0 : 1)
  state.round = readRound(state.chess, state.completedMoves)
  const card = (id, owner, index) => ({ id: `tactics:${owner}:${index}:${id}`, owner, definition: ARTIFACTS.find(artifact => artifact.id === id) })
  state.hands = { [turn]: (position.hand ?? []).map((id, i) => card(id, turn, i)), [other]: (position.opponentHand ?? []).map((id, i) => card(id, other, i)) }
  for (const [square, id] of Object.entries(position.ownTiles ?? {})) state.artifacts.tiles[square] = { ...card(id, turn, square), attachedAt: 0 }
  state.phase = position.phase
  state.positions = [gamePositionKey(state)]
  return state
}

export function observe(position) {
  const state = scenario(position)
  return new HeadlessGame({ initialState: state, seed: state.seed }).observe(state.chess.turn())
}

/** Whether `choice` solves the position. */
export function solved(position, choice) {
  if (position.accept) return position.accept.includes(choice)
  return choice !== null && !position.forbid.includes(choice)
}
