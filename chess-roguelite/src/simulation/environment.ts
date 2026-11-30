import { Chess, type Color, type Square } from 'chess.js'
import type { ArtifactCard } from '../game/artifacts.ts'
import { actionCatalogue, type ActionEntry } from '../game/actions.ts'
import { createGameState, dispatchGame, gameStatus } from '../game/state.ts'
import type { GameState } from '../game/types.ts'
import { visibleGameState } from '../game/visibility.ts'
import type { ActionOption, ActionRecord, MatchResult, MatchStatistics, Observation, StepResult } from './protocol.ts'

export type EnvironmentOptions = { seed?: string; maxTurns?: number; maxActions?: number; includeControls?: boolean; initialState?: GameState }
const ongoing = (): MatchResult => ({ terminal: false, terminated: false, truncated: false, winner: null, reason: null, rewards: { w: 0, b: 0 } })
function positiveInteger(value: number, name: string) {
  if (!Number.isSafeInteger(value) || value < 1) throw new RangeError(`${name} must be a positive safe integer.`)
  return value
}

// Trusted scenario initialization for rule fixtures and tests. Never an observation
// or policy API. Copy every mutable field and omit the browser's undo chain.
function copyScenario(state: GameState): GameState {
  const card = <T extends ArtifactCard>(value: T): T => ({ ...value, definition: { ...value.definition, visual: { ...value.definition.visual } } })
  const map = (values: GameState['artifacts']['pieces']) => Object.fromEntries(Object.entries(values).map(([square, value]) => [square, value ? card(value) : value]))
  return { ...state, chess: new Chess(state.chess.fen()), previous: undefined,
    hands: { w: state.hands.w.map(card), b: state.hands.b.map(card) },
    round: { ...state.round, movesRemaining: { ...state.round.movesRemaining } },
    artifacts: { tiles: map(state.artifacts.tiles), pieces: map(state.artifacts.pieces) },
    mimics: state.mimics.map(link => ({ ...link })), frozen: { ...state.frozen }, frozenBy: { ...state.frozenBy },
    stasis: { ...state.stasis }, stasisBy: { ...state.stasisBy }, pieceOrigins: { ...state.pieceOrigins },
    positions: [...state.positions], actionLog: state.actionLog.map(action => ({ ...action })),
    lastMove: state.lastMove ? Object.assign(Object.create(Object.getPrototypeOf(state.lastMove)), state.lastMove) : undefined }
}

// The single allowlist that turns full state into one player's private view.
// Never serialize GameState or visibleGameState instead of this.
export function privateObservation(state: GameState, viewer: Color, { result, check, candidates }: {
  result: MatchResult; check: boolean; candidates: (visible: GameState) => ActionOption[]
}): Observation {
  const visible = visibleGameState(state, viewer)
  const artifacts = (category: 'tiles' | 'pieces') => Object.entries(visible.artifacts[category]).map(([square, card]) => ({
    square, artifactId: card!.definition.id, owner: card!.owner, ...(card!.armed !== undefined ? { armed: card!.armed } : {}),
  }))
  return {
    schemaVersion: 1, viewer, toPlay: state.chess.turn(), phase: state.phase, fen: state.chess.fen(),
    board: state.chess.board().flat().filter(piece => piece !== null).map(({ square, type, color }) => ({ square, type, color })),
    hand: state.hands[viewer].map((card, slot) => ({ slot, artifactId: card.definition.id, name: card.definition.name, type: card.definition.type, rarity: card.definition.rarity, locked: !!card.locked, pending: !!card.pending })),
    opponentHandCount: state.hands[viewer === 'w' ? 'b' : 'w'].length,
    artifacts: { tiles: artifacts('tiles'), pieces: artifacts('pieces') },
    frozen: Object.entries(visible.frozen).map(([square, untilRound]) => ({ square, owner: viewer, untilRound: untilRound! })),
    stasis: Object.entries(visible.stasis).map(([square, expiry]) => ({ square, owner: viewer, remainingMoves: expiry! - state.completedMoves })),
    mimics: visible.mimics.map(({ a, b, owner }) => ({ a, b, owner })),
    origins: Object.entries(state.pieceOrigins).filter(([square]) => state.chess.get(square as Square)?.color === viewer).map(([square, from]) => ({ square, from: from! })),
    currentRound: state.round.currentRound, completedTurns: state.completedMoves, movesRemaining: { ...state.round.movesRemaining },
    check, actionVisibility: 'visible-candidates', actionCandidates: candidates(visible), result,
  }
}

/** Private observation of a live (e.g. browser) game, for an AI seat. No caps apply. */
export function observeGameState(state: GameState, viewer: Color): Observation {
  const status = gameStatus(state)
  const result: MatchResult = status.over
    ? { terminal: true, terminated: true, truncated: false, winner: status.winner, reason: status.reason,
        rewards: { w: status.winner === 'w' ? 1 : status.winner === 'b' ? -1 : 0, b: status.winner === 'b' ? 1 : status.winner === 'w' ? -1 : 0 } }
    : ongoing()
  return privateObservation(state, viewer, { result, check: status.check,
    candidates: visible => viewer === state.chess.turn() && !status.over
      ? actionCatalogue(visible, { checkTerminal: false }).map(entry => ({ ...entry.option })) : [] })
}

export class HeadlessGame {
  #state: GameState
  #seed: string
  #maxTurns: number
  #maxActions: number
  #includeControls: boolean
  #records: ActionRecord[] = []
  #attempts = 0
  #invalid = 0
  #errors = 0
  #usage: MatchStatistics['artifactUsage'] = {}
  #activations: MatchStatistics['artifactActivations'] = {}
  #override: MatchResult | null = null
  #catalogue: { state: GameState; entries: ActionEntry[] } | null = null
  #status: { state: GameState; value: ReturnType<typeof gameStatus> } | null = null
  // Private candidates for (state, viewer); observe() is requested repeatedly per state.
  #candidates: { state: GameState; viewer: Color; options: ActionOption[] } | null = null

  constructor({ seed, maxTurns = 300, maxActions = maxTurns * 6, includeControls = false, initialState }: EnvironmentOptions = {}) {
    this.#maxTurns = positiveInteger(maxTurns, 'maxTurns')
    this.#maxActions = positiveInteger(maxActions, 'maxActions')
    this.#includeControls = includeControls
    if (initialState && seed !== undefined && seed !== initialState.seed) throw new RangeError('Scenario seed must match its card instances.')
    this.#seed = String(seed ?? initialState?.seed ?? '0')
    this.#state = initialState ? copyScenario(initialState) : createGameState(this.#seed)
  }

  reset(seed = this.#seed): Observation {
    this.#seed = String(seed)
    this.#state = createGameState(this.#seed)
    this.#records = []; this.#attempts = 0; this.#invalid = 0; this.#errors = 0
    this.#usage = {}; this.#activations = {}; this.#override = null
    this.#catalogue = null; this.#status = null
    return this.observe('w')
  }

  currentPlayer(): Color { return this.#state.chess.turn() }

  #readStatus() {
    if (this.#status?.state !== this.#state) {
      try { this.#status = { state: this.#state, value: gameStatus(this.#state) } }
      catch {
        this.#markError()
        this.#status = { state: this.#state, value: { title: 'Simulation error', description: '', turn: this.currentPlayer(), over: false, check: false, winner: null, reason: null, continuation: false } }
      }
    }
    return this.#status!.value
  }

  #markError() {
    if (this.#override) return
    this.#errors++
    this.#override = { ...ongoing(), terminal: true, truncated: true, reason: 'simulation-error' }
  }

  result(): MatchResult {
    if (this.#override) return structuredClone(this.#override)
    const status = this.#readStatus()
    if (this.#override) return structuredClone(this.#override)
    if (status.over) return {
      terminal: true, terminated: true, truncated: false, winner: status.winner, reason: status.reason,
      rewards: { w: status.winner === 'w' ? 1 : status.winner === 'b' ? -1 : 0, b: status.winner === 'b' ? 1 : status.winner === 'w' ? -1 : 0 },
    }
    const reason = this.#state.completedMoves >= this.#maxTurns ? 'max-turns' : this.#attempts >= this.#maxActions ? 'max-actions' : null
    return reason ? { ...ongoing(), terminal: true, truncated: true, reason } : ongoing()
  }

  #entries(): ActionEntry[] {
    if (this.result().terminal) return []
    if (this.#catalogue?.state !== this.#state) this.#catalogue = {
      state: this.#state,
      entries: actionCatalogue(this.#state, { includeControls: this.#includeControls, checkTerminal: false }),
    }
    return this.#catalogue!.entries
  }

  // Trusted legality oracle for simulation/benchmarks. Missing actions can reveal
  // hidden constraints: do not insert this list into a private policy observation.
  legalActions(): ActionOption[] { return this.#entries().map(entry => ({ ...entry.option })) }

  observe(viewer: Color): Observation {
    if (viewer !== 'w' && viewer !== 'b') throw new RangeError('viewer must be w or b.')
    const result = this.result()
    return privateObservation(this.#state, viewer, {
      result, check: this.#readStatus().check,
      candidates: visible => viewer === this.#state.chess.turn() && !result.terminal ? this.#visibleCandidates(viewer, visible) : [],
    })
  }

  #visibleCandidates(viewer: Color, visible: GameState): ActionOption[] {
    if (this.#candidates?.state !== this.#state || this.#candidates.viewer !== viewer) this.#candidates = {
      state: this.#state, viewer, options: actionCatalogue(visible, { includeControls: this.#includeControls, checkTerminal: false }).map(entry => entry.option),
    }
    return this.#candidates.options.map(option => ({ ...option }))
  }

  step(actionId: string, player = this.currentPlayer()): StepResult {
    const respond = (accepted: boolean, error: string | null): StepResult => ({ accepted, error, result: this.result(), completedTurns: this.#state.completedMoves })
    if (this.result().terminal) return respond(false, 'The match has ended.')
    const entry = player === this.currentPlayer() ? this.#entries().find(entry => entry.option.id === actionId) : undefined
    this.#attempts++
    if (!entry) {
      this.#invalid++
      return respond(false, 'That action is unavailable.')
    }
    try {
      const before = this.#state
      const next = dispatchGame(before, entry.action)
      if (next.error) { this.#invalid++; return respond(false, 'That action is unavailable.') }
      // The engine preserves UI undo snapshots. Simulation replays use the
      // external action log instead, avoiding a growing chain of live Chesses.
      this.#state = { ...next.state, previous: undefined }
      this.#records.push({ index: this.#records.length, player, phase: before.phase, action: { ...entry.option }, completedTurns: this.#state.completedMoves, round: this.#state.round.currentRound, fen: this.#state.chess.fen() })
      if (entry.option.artifactId) {
        const counts = entry.option.kind === 'play' ? this.#usage : this.#activations
        counts[entry.option.artifactId] = (counts[entry.option.artifactId] ?? 0) + 1
      }
      return respond(true, null)
    } catch {
      this.abort()
      return respond(false, 'Simulation error.')
    }
  }

  abort(): void {
    if (this.#override || this.#readStatus().over) return
    this.#markError()
  }

  statistics(): MatchStatistics {
    return { completedTurns: this.#state.completedMoves, actions: this.#records.length, invalidActions: this.#invalid,
      simulationErrors: this.#errors, artifactUsage: { ...this.#usage }, artifactActivations: { ...this.#activations } }
  }

  // Administrative full replay record; never included in player observations.
  history(): ActionRecord[] { return structuredClone(this.#records) }

  /** Trusted/administrative: the authoritative state (immutable snapshot), for referees
   * such as self-play statistics. Never pass it, its seed or derived data to an agent. */
  adminState(): GameState { return this.#state }
}
