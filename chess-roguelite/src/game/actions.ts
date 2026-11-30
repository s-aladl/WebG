import type { Move } from 'chess.js'
import type { ArtifactId } from './artifacts.ts'
import { candidateMoves } from './artifactRules.ts'
import { artifactPhaseActions } from './artifactPhase.ts'
import { gameStatus, type GameAction } from './state.ts'
import type { GameState } from './types.ts'
import type { Promotion } from './types.ts'

export type ActionOption = {
  id: string
  kind: 'move' | 'play' | 'activate' | 'skip' | 'lock' | 'resign'
  from?: string
  to?: string
  promotion?: string
  cardSlot?: number
  target?: string
  artifactId?: ArtifactId
}

export type ActionEntry = { option: ActionOption; action: GameAction }
export type ActionCatalogueOptions = { includeControls?: boolean; checkTerminal?: boolean }

// A target is part of a committed action; selecting/cancelling targets in React
// remains presentation state. Both humans and policies build this same action.
export { playCardAction } from './artifactPhase.ts'

/** The versioned option and engine action for a Chess Move Phase move. */
export function moveEntry(move: Move): ActionEntry {
  return {
    option: { id: `v1:move:${move.from}:${move.to}:${move.promotion ?? '-'}`, kind: 'move', from: move.from, to: move.to, ...(move.promotion ? { promotion: move.promotion } : {}) },
    action: { type: 'move', from: move.from, to: move.to, ...(move.promotion ? { promotion: move.promotion as Promotion } : {}) },
  }
}

/** The versioned option for an Artifact Phase action (skip, card play or Reverse) of the side to move. */
export function artifactEntry(state: GameState, action: GameAction): ActionEntry | null {
  if (action.type === 'skip') return { option: { id: 'v1:skip', kind: 'skip' }, action }
  if (action.type === 'place' || action.type === 'castle-seal') {
    const cardSlot = state.hands[state.chess.turn()].findIndex(card => card.id === action.cardId)
    const card = state.hands[state.chess.turn()][cardSlot]
    if (!card) return null
    const target = action.type === 'place' ? action.square : undefined
    return { option: { id: `v1:play:${cardSlot}:${target ?? '-'}`, kind: 'play', cardSlot, artifactId: card.definition.id, ...(target ? { target } : {}) }, action }
  }
  if (action.type === 'reverse') return { option: { id: `v1:activate:reverse:${action.square}`, kind: 'activate', artifactId: 'reverse', target: action.square }, action }
  return null
}

// Versioned, state-relative hand slots replace secret, seed-bearing instance IDs.
// No parser executes arbitrary input: resolve an ID in the current catalogue.
export function actionCatalogue(state: GameState, { includeControls = false, checkTerminal = true }: ActionCatalogueOptions = {}): ActionEntry[] {
  if (checkTerminal && gameStatus(state).over) return []
  const player = state.chess.turn()
  const entries: ActionEntry[] = []
  if (state.phase === 'move') {
    for (const move of candidateMoves(state)) entries.push(moveEntry(move))
  } else {
    for (const action of artifactPhaseActions(state)) {
      const entry = artifactEntry(state, action)
      if (entry) entries.push(entry)
    }
  }
  if (includeControls) {
    state.hands[player].forEach((card, cardSlot) => entries.push({
      option: { id: `v1:lock:${cardSlot}`, kind: 'lock', cardSlot }, action: { type: 'lock', player, cardId: card.id },
    }))
    entries.push({ option: { id: 'v1:resign', kind: 'resign' }, action: { type: 'resign', player } })
  }
  return entries.sort((a, b) => a.option.id.localeCompare(b.option.id, 'en'))
}
