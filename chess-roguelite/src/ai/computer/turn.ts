import type { Color } from 'chess.js'
import { actionCatalogue } from '../../game/actions.ts'
import type { GameAction } from '../../game/state.ts'
import type { GameState } from '../../game/types.ts'
import { observeGameState } from '../../simulation/environment.ts'
import type { ActionOption, Observation } from '../../simulation/protocol.ts'

/** Picks an action id from a private observation and visible proposals (e.g. a Web Worker). */
export type Chooser = (observation: Observation, proposals: ActionOption[]) => Promise<string | null>

/**
 * One action for a computer seat in a live game. The chooser receives only that
 * seat's private observation, never GameState. The exact catalogue is the
 * acceptance check, as in the headless environment: a choice that a hidden enemy
 * effect makes illegal is retried without it. If every visible proposal fails,
 * fall back to Skip (Artifact Phase) or the first legal action so play continues.
 */
export async function decideComputerAction(state: GameState, player: Color, choose: Chooser, maxAttempts = 8): Promise<GameAction | null> {
  const observation = observeGameState(state, player)
  if (observation.result.terminal || observation.toPlay !== player) return null
  const legal = actionCatalogue(state, { checkTerminal: false })
  const rejected = new Set<string>()
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const proposals = observation.actionCandidates.filter(action => !rejected.has(action.id))
    if (!proposals.length) break
    const id = await choose(observation, proposals)
    if (!id) break
    const entry = legal.find(candidate => candidate.option.id === id)
    if (entry) return entry.action
    rejected.add(id)
  }
  return (legal.find(entry => entry.option.kind === 'skip') ?? legal[0])?.action ?? null
}
