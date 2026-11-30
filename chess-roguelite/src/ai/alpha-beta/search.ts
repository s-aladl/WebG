import type { Move } from 'chess.js'
import { actionCatalogue, type ActionEntry } from '../../game/actions.ts'
import { enterMovePhase, possibleArtifactPhaseResults } from '../../game/artifactPhase.ts'
import { candidateCaptures, candidateMoves } from '../../game/artifactRules.ts'
import { automaticDrawReason } from '../../game/continuation.ts'
import { phaseAttacksKing } from '../../game/phase.ts'
import { applyCandidateMove } from '../../game/state.ts'
import type { GameState } from '../../game/types.ts'
import { artifactScore, createHeuristicAgent, type Agent } from '../../simulation/agents.ts'
import type { ActionOption, Observation } from '../../simulation/protocol.ts'
import { features, PIECE_VALUE } from './features.ts'
import { DEFAULT_WEIGHTS, evaluateFeatures, type Weights } from './weights.ts'
import { searchWorld } from './world.ts'

export type SearchSettings = {
  /** Deterministic work budget: evaluated plus expanded positions per decision. */
  nodes: number
  maxDepth: number
  /** Maximum capture/evasion plies after the nominal depth. */
  quiescence: number
  /** Card plays searched per Artifact Phase, ranked by the heuristic prior. */
  cardOptions: number
  /** Centipawns per heuristic prior unit for card plays (long-term trap value). */
  cardPrior: number
  /** Optional wall-clock cap for interactive play; 0 keeps decisions reproducible. */
  timeMs: number
  weights: Weights
}
export const DEFAULT_SEARCH: SearchSettings = { nodes: 600, maxDepth: 4, quiescence: 4, cardOptions: 5, cardPrior: 25, timeMs: 0, weights: DEFAULT_WEIGHTS }
export type DecisionStatistics = { decisions: number; nodes: number; milliseconds: number; depthTotal: number; fallbacks: number }

const MATE = 1_000_000
const OUT_OF_BUDGET = Symbol('budget')
// Gamble outcomes in possibleArtifactPhaseResults' fixed roll order.
const PAWN_GAMBLE = [0.6, 0.35 / 3, 0.35 / 3, 0.35 / 3, 0.05]
const PIECE_GAMBLE = [0.7, 0.3]
const moveId = (move: Move) => `v1:move:${move.from}:${move.to}:${move.promotion ?? '-'}`
const inCheck = (state: GameState) => state.chess.isCheck() || phaseAttacksKing(state.chess, state.artifacts, state.chess.turn())

/**
 * Hybrid search policy for one seat. It reconstructs a private world from the
 * observation, then runs negamax alpha-beta with iterative deepening and
 * quiescence through the authoritative engine transitions. Card choices use
 * exact expectations over Gamble outcomes plus a heuristic prior for delayed
 * value. Unknown enemy cards/effects are absent from the world (optimistic).
 */
export function createSearchAgent(options: Partial<SearchSettings> = {}): Agent & { settings: SearchSettings; statistics: DecisionStatistics } {
  const settings: SearchSettings = { ...DEFAULT_SEARCH, ...options }
  for (const key of ['nodes', 'maxDepth', 'cardOptions'] as const) if (!Number.isSafeInteger(settings[key]) || settings[key] < 1) throw new RangeError(`${key} must be a positive integer.`)
  if (!Number.isSafeInteger(settings.quiescence) || settings.quiescence < 0) throw new RangeError('quiescence must be a nonnegative integer.')
  if (!(settings.timeMs >= 0) || !Number.isFinite(settings.cardPrior)) throw new RangeError('timeMs and cardPrior must be finite and nonnegative.')
  const statistics: DecisionStatistics = { decisions: 0, nodes: 0, milliseconds: 0, depthTotal: 0, fallbacks: 0 }
  const fallback = createHeuristicAgent('search-fallback')

  return {
    name: 'search', settings, statistics,
    choose(observation: Observation, proposals: readonly ActionOption[] = observation.actionCandidates): string | null {
      const started = performance.now()
      // Only the player's own visible proposals (minus rejections) are eligible.
      const visible = new Set(observation.actionCandidates.map(action => action.id))
      const allowed = proposals.filter(action => visible.has(action.id) && action.kind !== 'lock' && action.kind !== 'resign')
      let nodes = 0, completedDepth = 0
      const finish = (choice: string | null) => {
        const elapsed = performance.now() - started
        statistics.decisions++; statistics.nodes += nodes; statistics.milliseconds += elapsed; statistics.depthTotal += completedDepth
        return choice
      }
      if (!allowed.length || observation.result.terminal || observation.viewer !== observation.toPlay) return finish(null)
      if (allowed.length === 1) return finish(allowed[0].id)
      const ids = new Set(allowed.map(action => action.id))
      const root = observation.viewer
      const spend = () => {
        if (++nodes > settings.nodes || (settings.timeMs > 0 && performance.now() - started > settings.timeMs)) throw OUT_OF_BUDGET
      }
      const evaluate = (state: GameState) => evaluateFeatures(features(state, state.chess.turn()), settings.weights)
      const killers: string[][] = []
      const order = (moves: Move[], ply: number, first?: string) => moves.map(move => {
        const id = moveId(move)
        const victim = move.captured ? PIECE_VALUE[move.captured] * 10 - PIECE_VALUE[move.piece] : 0
        const score = (id === first ? 1e6 : 0) + (move.captured ? 1000 + victim * 10 : 0) + (move.promotion ? 900 : 0) + (killers[ply]?.includes(id) ? 500 : 0)
        return { move, id, score }
      }).sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
      const remember = (ply: number, id: string) => { const list = killers[ply] ??= []; if (!list.includes(id)) { list.unshift(id); list.length = Math.min(list.length, 2) } }

      // Side-to-move perspective. `state` starts a turn (Artifact Phase); inside
      // search, both sides skip cards: our future hands are unknown after refresh
      // and the opponent's are hidden.
      const quiesce = (state: GameState, alpha: number, beta: number, ply: number, depth: number): number => {
        spend()
        const draw = ply > 0 && automaticDrawReason(state)
        if (draw) return 0
        const moveState = enterMovePhase(state)
        if (inCheck(state) && depth > 0) {
          const evasions = candidateMoves(moveState)
          if (!evasions.length) return -(MATE - ply)
          let best = -Infinity
          for (const { move } of order(evasions, ply)) {
            const child = applyCandidateMove(moveState, move)
            if (!child) continue
            best = Math.max(best, -quiesce(child, -beta, -Math.max(alpha, best), ply + 1, depth - 1))
            if (best >= beta) return best
          }
          return best === -Infinity ? evaluate(state) : best
        }
        const stand = evaluate(state)
        if (stand >= beta || depth <= 0) return stand
        alpha = Math.max(alpha, stand)
        for (const { move } of order(candidateCaptures(moveState), ply)) {
          const child = applyCandidateMove(moveState, move)
          if (!child) continue
          const score = -quiesce(child, -beta, -alpha, ply + 1, depth - 1)
          if (score >= beta) return score
          alpha = Math.max(alpha, score)
        }
        return alpha
      }
      const negamax = (state: GameState, depth: number, alpha: number, beta: number, ply: number): number => {
        if (depth <= 0) return quiesce(state, alpha, beta, ply, settings.quiescence)
        spend()
        if (ply > 0 && automaticDrawReason(state)) return 0
        return searchMoves(enterMovePhase(state), depth, alpha, beta, ply).score
      }
      // Chess Move Phase of the side to move: best move and its score.
      const searchMoves = (state: GameState, depth: number, alpha: number, beta: number, ply: number, first?: string, filter?: Set<string>) => {
        const moves = candidateMoves(state).filter(move => !filter || filter.has(moveId(move)))
        if (!moves.length) return { score: filter ? -MATE : inCheck(state) ? -(MATE - ply) : 0, id: null as string | null }
        let best = -Infinity, bestId: string | null = null
        for (const { move, id } of order(moves, ply, first)) {
          const child = applyCandidateMove(state, move)
          if (!child) continue
          // Every chess action completes the turn (Phoenix-blocked captures included).
          const score = -negamax(child, depth - 1, -beta, -Math.max(alpha, best), ply + 1)
          if (score > best) { best = score; bestId = id }
          if (best >= beta) { if (!move.captured) remember(ply, id); break }
        }
        return { score: best, id: bestId }
      }
      // Value for the root player after an artifact-phase action resolves.
      const afterArtifact = (state: GameState, depth: number): number => {
        if (state.chess.turn() !== root) return -negamax(state, depth - 1, -Infinity, Infinity, 1) // checking card ended the turn
        return searchMoves(state.phase === 'move' ? state : enterMovePhase(state), depth, -Infinity, Infinity, 0).score
      }

      let choice: string | null = null
      try {
        const world = searchWorld(observation)
        if (observation.phase === 'move') {
          for (let depth = 1; depth <= settings.maxDepth; depth++) {
            const result = searchMoves(world, depth, -Infinity, Infinity, 0, choice ?? undefined, ids)
            if (result.id) choice = result.id
            completedDepth = depth
            if (Math.abs(result.score) > MATE / 2) break
          }
        } else {
          const entries = cardOptions(world, observation, allowed, settings)
          for (let depth = 1; depth <= settings.maxDepth; depth++) {
            let best = -Infinity, bestId: string | null = null
            for (const { entry, prior } of entries) {
              const outcomes = outcomesOf(world, entry)
              if (!outcomes.length) continue
              let value = 0
              for (const { state, probability } of outcomes) value += probability * afterArtifact(state, depth)
              value += prior
              if (value > best) { best = value; bestId = entry.option.id }
            }
            if (bestId) choice = bestId
            completedDepth = depth
          }
        }
      } catch (error) {
        if (error !== OUT_OF_BUDGET) throw error
      }
      if (!choice || !ids.has(choice)) {
        statistics.fallbacks++
        choice = fallback.choose(observation, allowed)
      }
      return finish(choice)
    },
  }
}

/** Skip, Reverse activations and the best-ranked card plays, in deterministic order. */
function cardOptions(world: GameState, observation: Observation, allowed: readonly ActionOption[], settings: SearchSettings) {
  const ids = new Set(allowed.map(action => action.id))
  const board = new Map(observation.board.map(piece => [piece.square, piece]))
  const entries = actionCatalogue(world, { checkTerminal: false }).filter(entry => ids.has(entry.option.id))
  const plays = entries.filter(entry => entry.option.kind === 'play')
    .map(entry => ({ entry, prior: settings.cardPrior * artifactScore(entry.option, observation, board) }))
    .sort((a, b) => b.prior - a.prior || (a.entry.option.id < b.entry.option.id ? -1 : 1))
    .slice(0, settings.cardOptions)
  return [...entries.filter(entry => entry.option.kind !== 'play').map(entry => ({ entry, prior: 0 })), ...plays]
}

/** Every outcome with its probability. Gamble uses the published odds over all
 * outcomes, never this world's seeded roll; other actions are deterministic here. */
function outcomesOf(world: GameState, entry: ActionEntry): { state: GameState; probability: number }[] {
  const results = possibleArtifactPhaseResults(world, entry.action)
  if (results.some(result => result.error)) return []
  if (entry.option.artifactId !== 'gamble' || entry.option.kind !== 'play') return [{ state: results[0].state, probability: 1 }]
  const odds = results.length === PAWN_GAMBLE.length ? PAWN_GAMBLE : PIECE_GAMBLE
  return results.map((result, index) => ({ state: result.state, probability: odds[index] }))
}

