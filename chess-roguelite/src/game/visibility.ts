import type { Color, Square } from 'chess.js'
import { ARTIFACTS, type ArtifactCard } from './artifacts.ts'
import type { GameState } from './types.ts'

// Rendering projection only. Full state always goes to the authoritative dispatcher.
export function visibleGameState(state: GameState, viewer: Color): GameState {
  const owned = <T extends { owner: Color }>(map: Partial<Record<Square, T>>) =>
    Object.fromEntries(Object.entries(map).filter(([, value]) => value?.owner === viewer)) as Partial<Record<Square, T>>
  return { ...state,
    artifacts: { tiles: owned(state.artifacts.tiles), pieces: owned(state.artifacts.pieces) },
    mimics: state.mimics.filter(link => link.owner === viewer),
    frozen: Object.fromEntries(Object.entries(state.frozen).filter(([square]) => state.frozenBy[square as Square] === viewer)),
    stasis: Object.fromEntries(Object.entries(state.stasis).filter(([square]) => state.stasisBy[square as Square] === viewer)),
    frozenBy: Object.fromEntries(Object.entries(state.frozenBy).filter(([, owner]) => owner === viewer)),
    stasisBy: Object.fromEntries(Object.entries(state.stasisBy).filter(([, owner]) => owner === viewer)),
  }
}
export function visibleHand(state: GameState, player: Color, viewer: Color): readonly (ArtifactCard | null)[] {
  return state.hands[player].map(card => player === viewer ? card : null)
}
export function visibleActionMessages(before: GameState, after: GameState, viewer: Color) {
  const ids = new Set<string>()
  const names = new Map<string, string>()
  for (const state of [before, after]) {
    for (const card of [...state.hands[viewer], ...Object.values(state.artifacts.tiles), ...Object.values(state.artifacts.pieces)]) {
      if (card?.owner === viewer) { ids.add(card.id); names.set(card.id, card.definition.name) }
    }
    for (const link of state.mimics) if (link.owner === viewer) { ids.add(link.id); names.set(link.id, 'Mimic') }
  }
  return after.actionLog.slice(before.actionLog.length).filter(action => ids.has(action.artifactId)).map(action => {
    let message = action.message
    for (const artifact of ARTIFACTS) if (artifact.name !== names.get(action.artifactId)) message = message.split(artifact.name).join('a hidden artifact')
    return message
  }).join(' ')
}

