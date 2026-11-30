import type { Color, Move, Square } from 'chess.js'
import { artifactEntry, moveEntry } from '../../../game/actions.ts'
import { applyArtifactPhaseAction, artifactPhaseProposals, enterMovePhase, playCardAction, possibleArtifactPhaseResults } from '../../../game/artifactPhase.ts'
import { moveProposals } from '../../../game/artifactRules.ts'
import { automaticDrawReason, hasArtifactContinuation } from '../../../game/continuation.ts'
import { gambleRolls } from '../../../game/gamble.ts'
import { applyMoveProposal, gameStatus } from '../../../game/state.ts'
import type { GameState } from '../../../game/types.ts'
import { visibleGameState } from '../../../game/visibility.ts'
import type { ActionOption, Observation } from '../../../simulation/protocol.ts'
import { sampleWorld, type BeliefMode, type BeliefPrior } from './determinize.ts'
import { observationOf, type Evaluator } from './evaluator.ts'
import { edgeKey, inCheck, privatePart, publicKey } from './keys.ts'
import { dirichlet, type Random } from './random.ts'

/**
 * Neural-network-guided Information Set MCTS for one player (the "searcher").
 *
 * Multiple-observer ISMCTS (Cowling, Powley & Whitehouse 2012) with PUCT
 * selection (AlphaZero). Each simulation plays one determinization (a full
 * hypothetical state sampled from the searcher's private observation) down two
 * trees at once:
 *
 * - the searcher's tree, whose nodes are the searcher's information sets
 *   (children keyed by the searcher's private observation, so opponent card
 *   plays the searcher cannot see lead to the same node), and
 * - the opponent's tree, keyed by public observations plus the opponent's own
 *   in-tree actions (the searcher's hidden plays merge; the opponent's sampled
 *   root information is shared across worlds, with per-world action availability).
 *
 * The acting player selects in its own tree, so neither player's statistics can
 * condition on information that player does not hold (no leakage), and a single
 * action choice per information set avoids PIMC's strategy fusion. Actions differ
 * between worlds (hidden walls, different opponent hands): PUCT uses ISMCTS
 * availability counts, and legality is checked lazily by the engine when an
 * action is selected. Gamble is a chance node at the published odds; Hunger and
 * card refreshes resolve from each world's fresh seed. Values flip sign only when
 * control passes to the other player (card plays and free Reverses keep the same
 * actor), never per ply. `mode: 'pimc'` runs conventional perfect-information MCTS
 * in each world separately and sums root visits (the determinized baseline).
 */
export type MctsSettings = {
  simulations: number
  cPuct: number
  /** Sampled determinizations, played round-robin by simulations. */
  worlds: number
  belief: BeliefMode
  mode: 'ismcts' | 'pimc'
  /** First-play urgency reduction for unvisited actions (LC0-style). */
  fpuReduction: number
  /** Root Dirichlet noise weight (0 for evaluation and play). */
  dirichletEpsilon: number
  /** Total Dirichlet concentration: alpha = dirichletAlpha / actions, clamped to [0.01, 1]. */
  dirichletAlpha: number
  /** Softmax temperature applied to network priors (LC0-style; > 1 flattens them so
   * moves the network underrates still get explored). 1 = the network's own priors. */
  policyTemperature: number
  /** Completed turns after which a line is scored 0 (the match cap). */
  maxTurns: number
  /** Optional wall-clock cap in ms (0 keeps results reproducible). */
  timeMs: number
}
export const DEFAULT_MCTS: MctsSettings = { simulations: 128, cPuct: 1.5, worlds: 8, belief: 'full', mode: 'ismcts', fpuReduction: 0.2, dirichletEpsilon: 0, dirichletAlpha: 10, policyTemperature: 1, maxTurns: 200, timeMs: 0 }

export type SearchStatistics = {
  simulations: number; evaluations: number; transitions: number; illegal: number; nodes: number
  maxDepth: number; depthTotal: number; terminalLeaves: number; worldsRejected: number; milliseconds: number
}
export type SearchResult = {
  options: ActionOption[]
  visits: Float64Array
  /** Mean value of each root action for the searcher (NaN if unvisited). */
  q: Float64Array
  priors: Float64Array
  /** Visit-weighted root value for the searcher (network value if nothing was searched). */
  value: number
  networkValue: number
  statistics: SearchStatistics
}

class Edge {
  readonly key: string
  visits = 0
  valueSum = 0
  available = 0
  constructor(key: string) { this.key = key }
}
type Expansion = { options: ActionOption[]; moves: (Move | undefined)[]; edges: Edge[]; priors: Float64Array; value: number }
class Node {
  readonly children = new Map<string, Node>()
  readonly edges = new Map<string, Edge>()
  readonly expansions = new Map<string, Expansion>()
  visits = 0
  valueSum = 0
  edge(key: string) {
    let edge = this.edges.get(key)
    if (!edge) { edge = new Edge(key); this.edges.set(key, edge) }
    return edge
  }
}
type Outcomes = { states: GameState[]; probabilities: number[] }
type Transition = GameState | Outcomes | null
type Leaf = { value: number; actor: Color; node: Node | null }

export function validateSettings(settings: MctsSettings): MctsSettings {
  for (const key of ['simulations', 'worlds', 'maxTurns'] as const) if (!Number.isSafeInteger(settings[key]) || settings[key] < 1) throw new RangeError(`${key} must be a positive integer.`)
  for (const key of ['cPuct', 'fpuReduction', 'dirichletEpsilon', 'dirichletAlpha', 'timeMs'] as const) if (!Number.isFinite(settings[key]) || settings[key] < 0) throw new RangeError(`${key} must be a finite non-negative number.`)
  if (!(settings.policyTemperature > 0) || !Number.isFinite(settings.policyTemperature)) throw new RangeError('policyTemperature must be positive.')
  if (settings.dirichletEpsilon > 1) throw new RangeError('dirichletEpsilon must be at most 1.')
  if (!['none', 'hand', 'full'].includes(settings.belief)) throw new RangeError('belief must be none, hand or full.')
  if (!['ismcts', 'pimc'].includes(settings.mode)) throw new RangeError('mode must be ismcts or pimc.')
  return settings
}

/**
 * Search from `observation` (the searcher's private view) over `proposals`, the
 * searcher's visible options minus any rejected ones. Uses only the observation,
 * `random` and public priors.
 */
export function searchObservation(observation: Observation, proposals: readonly ActionOption[], evaluator: Evaluator, settings: MctsSettings,
  { random, seed, prior = null }: { random: Random; seed: string; prior?: BeliefPrior | null }): SearchResult {
  validateSettings(settings)
  const started = performance.now()
  const me = observation.viewer
  const statistics: SearchStatistics = { simulations: 0, evaluations: 0, transitions: 0, illegal: 0, nodes: 2, maxDepth: 0, depthTotal: 0, terminalLeaves: 0, worldsRejected: 0, milliseconds: 0 }
  const options = proposals.filter(option => option.kind !== 'lock' && option.kind !== 'resign')
  if (!options.length) throw new RangeError('Search needs at least one proposal.')
  // Priors at temperature T: p_i^(1/T) renormalized, i.e. softmax(logits / T).
  const temper = (priors: Float64Array) => {
    if (settings.policyTemperature === 1) return priors
    const out = new Float64Array(priors.length)
    let sum = 0
    for (let i = 0; i < priors.length; i++) { out[i] = Math.pow(priors[i], 1 / settings.policyTemperature); sum += out[i] }
    for (let i = 0; i < priors.length; i++) out[i] = sum > 0 ? out[i] / sum : 1 / priors.length
    return out
  }
  const rootPrediction = evaluator.evaluate(observation, options)
  statistics.evaluations++
  const rootPriors = Float64Array.from(temper(rootPrediction.priors))
  if (settings.dirichletEpsilon > 0 && options.length > 1) {
    const noise = dirichlet(Math.min(1, Math.max(0.01, settings.dirichletAlpha / options.length)), options.length, random)
    for (let i = 0; i < options.length; i++) rootPriors[i] = (1 - settings.dirichletEpsilon) * rootPriors[i] + settings.dirichletEpsilon * noise[i]
  }
  const pimc = settings.mode === 'pimc'
  const meRoot = new Node(), oppRoot = new Node()
  const transitions = new WeakMap<GameState, Map<string, Transition>>()
  const terminals = new WeakMap<GameState, number | null>()
  const checks = new WeakMap<GameState, boolean>()
  const checked = (state: GameState) => { let value = checks.get(state); if (value === undefined) { value = inCheck(state); checks.set(state, value) } return value }
  // The match cap scores longer lines 0; uncapped live games (already past it) use none.
  const cap = observation.completedTurns < settings.maxTurns ? settings.maxTurns : Infinity

  // Worlds are sampled lazily; a world in which none of the searcher's visible
  // proposals is legal contradicts the observation and is replaced.
  const worlds: ({ state: GameState; tree: Node | null } | null)[] = new Array(settings.worlds).fill(null)
  let generation = 0
  const rootExpansion = (node: Node): Expansion => ({ options, moves: options.map(() => undefined), edges: options.map(option => node.edge(edgeKey(option))), priors: rootPriors, value: rootPrediction.value })
  const world = (index: number) => {
    let entry = worlds[index]
    if (!entry) {
      const state = sampleWorld(observation, { belief: settings.belief, prior, random, seed: `${seed}:w${index}:${generation++}` })
      const tree = pimc ? new Node() : null
      const key = privateKeyOf(state, me, checked(state))
      ;(tree ?? meRoot).expansions.set(key, rootExpansion(tree ?? meRoot))
      entry = worlds[index] = { state, tree }
    }
    return entry
  }
  const rootMoves = new Map<string, Move>()
  // Root moves: the visible proposals carry no Move objects, so resolve them once from
  // the root board (identical in every world).
  const resolveRootMoves = (state: GameState) => {
    if (rootMoves.size || state.phase !== 'move') return
    for (const move of moveProposals(visibleGameState(state, me))) rootMoves.set(moveEntry(move).option.id, move)
  }

  function privateKeyOf(state: GameState, viewer: Color, check: boolean, pub = publicKey(state, check)) {
    return `${pub}#${privatePart(state, viewer)}`
  }

  function terminalValue(state: GameState): number | null {
    const known = terminals.get(state)
    if (known !== undefined) return known
    let value: number | null = null
    if (state.completedMoves >= cap) value = 0
    else {
      const draw = automaticDrawReason(state)
      if (draw && (state.phase === 'move' || !hasArtifactContinuation(state))) value = 0
    }
    terminals.set(state, value)
    return value
  }
  /** No proposal is legal: the engine's adjudication (checkmate or stalemate). */
  function exactTerminal(state: GameState) {
    const status = gameStatus(state)
    if (!status.over) return 0
    return status.winner ? (status.winner === state.chess.turn() ? 1 : -1) : 0
  }
  /** In check, adjudicate exactly before evaluating, so mates score -1 at once. The
   * scan stops at the first legal move; only positions without one ask the engine. */
  const mates = new WeakMap<GameState, number | null>()
  function checkedTerminal(state: GameState): number | null {
    const known = mates.get(state)
    if (known !== undefined) return known
    let value: number | null = null
    const moving = state.phase === 'move' ? state : enterMovePhase(state)
    if (!moveProposals(moving).some(move => applyMoveProposal(moving, move) !== null)) {
      const status = gameStatus(state)
      if (status.over) value = status.winner ? (status.winner === state.chess.turn() ? 1 : -1) : 0
    }
    mates.set(state, value)
    return value
  }

  function expand(node: Node, state: GameState, actor: Color, check: boolean): Expansion {
    const visible = visibleGameState(state, actor)
    let expansionOptions: ActionOption[], moves: (Move | undefined)[]
    if (state.phase === 'move') {
      const proposed = moveProposals(visible)
      moves = proposed
      expansionOptions = proposed.map(move => moveEntry(move).option)
    } else {
      expansionOptions = []
      // The `none` belief ablation ignores the opponent's cards inside search.
      const cards = actor === me || settings.belief !== 'none'
      for (const action of artifactPhaseProposals(visible)) {
        const entry = artifactEntry(visible, action)
        if (entry && (cards || entry.option.kind !== 'play')) expansionOptions.push(entry.option)
      }
      moves = expansionOptions.map(() => undefined)
    }
    const prediction = evaluator.evaluate(observationOf(state, actor, check), expansionOptions)
    statistics.evaluations++
    return { options: expansionOptions, moves, edges: expansionOptions.map(option => node.edge(edgeKey(option))), priors: temper(prediction.priors), value: prediction.value }
  }

  function transition(state: GameState, expansion: Expansion, index: number, actor: Color): Transition {
    let cache = transitions.get(state)
    if (!cache) { cache = new Map(); transitions.set(state, cache) }
    const option = expansion.options[index]
    if (cache.has(option.id)) return cache.get(option.id)!
    statistics.transitions++
    let result: Transition = null
    if (option.kind === 'move') {
      const move = expansion.moves[index] ?? rootMoves.get(option.id)
      result = move ? applyMoveProposal(state, move) : null
    } else if (option.kind === 'skip') {
      result = state.phase === 'artifact' ? enterMovePhase(state) : null
    } else if (option.kind === 'activate' && option.target) {
      const applied = applyArtifactPhaseAction(state, { type: 'reverse', square: option.target })
      result = applied.error ? null : applied.state
    } else if (option.kind === 'play') {
      const card = state.hands[actor][option.cardSlot ?? -1]
      const action = card && card.definition.id === option.artifactId ? playCardAction(card, option.target) : null
      if (action && card.definition.id === 'gamble' && action.type === 'place') {
        // Valid only if every outcome is valid (the engine's rule), then a chance node.
        const results = possibleArtifactPhaseResults(state, action)
        const piece = state.chess.get(action.square as Square)
        result = piece && results.every(entry => !entry.error)
          ? { states: results.map(entry => entry.state), probabilities: gambleRolls(piece.type).map(outcome => outcome.probability) }
          : null
      } else if (action) {
        const applied = applyArtifactPhaseAction(state, action)
        result = applied.error ? null : applied.state
      }
    }
    cache.set(option.id, result)
    return result
  }

  /** PUCT over the options not yet known to be illegal in `state`; null if none is legal. */
  function select(node: Node, expansion: Expansion, state: GameState, actor: Color): { edge: Edge; state: GameState } | null {
    const count = expansion.options.length
    const cache = transitions.get(state)
    const open = new Uint8Array(count)
    for (let i = 0; i < count; i++) open[i] = cache?.get(expansion.options[i].id) === null ? 0 : 1
    for (;;) {
      let priorSum = 0, visitedPrior = 0
      for (let i = 0; i < count; i++) if (open[i]) { priorSum += expansion.priors[i]; if (expansion.edges[i].visits > 0) visitedPrior += expansion.priors[i] }
      if (priorSum <= 0) { let any = false; for (let i = 0; i < count; i++) if (open[i]) any = true; if (!any) return null; priorSum = 1 }
      const parentQ = node.visits > 0 ? node.valueSum / node.visits : expansion.value
      const fpu = parentQ - settings.fpuReduction * Math.sqrt(visitedPrior / priorSum)
      let best = -1, bestScore = -Infinity
      for (let i = 0; i < count; i++) {
        if (!open[i]) continue
        const edge = expansion.edges[i]
        const p = priorSum > 0 ? expansion.priors[i] / priorSum : 1 / count
        const q = edge.visits > 0 ? edge.valueSum / edge.visits : fpu
        const score = q + settings.cPuct * p * Math.sqrt(Math.max(1, edge.available)) / (1 + edge.visits)
        if (score > bestScore) { bestScore = score; best = i }
      }
      if (best < 0) return null
      const result = transition(state, expansion, best, actor)
      if (result === null) { open[best] = 0; statistics.illegal++; continue }
      for (let i = 0; i < count; i++) if (open[i]) expansion.edges[i].available++
      let next: GameState
      if ('states' in result) {
        let target = random(), index = 0
        while (index < result.probabilities.length - 1 && (target -= result.probabilities[index]) >= 0) index++
        next = result.states[index]
      } else next = result
      return { edge: expansion.edges[best], state: next }
    }
  }

  function simulate(index: number): boolean {
    const entry = world(index)
    let state = entry.state
    let meNode = entry.tree ?? meRoot, oppNode = entry.tree ?? oppRoot
    const path: { node: Node; edge: Edge; actor: Color }[] = []
    let leaf: Leaf | undefined
    for (let depth = 0; !leaf; depth++) {
      const actor = state.chess.turn()
      const terminal = terminalValue(state)
      if (terminal !== null) { leaf = { value: terminal, actor, node: null }; statistics.terminalLeaves++; break }
      const check = checked(state)
      const mated = check && depth > 0 ? checkedTerminal(state) : null
      if (mated !== null) { leaf = { value: mated, actor, node: null }; statistics.terminalLeaves++; break }
      const node = actor === me ? meNode : oppNode
      const pub = publicKey(state, check)
      const key = `${pub}#${privatePart(state, actor)}`
      let expansion = node.expansions.get(key)
      if (!expansion) {
        expansion = expand(node, state, actor, check)
        node.expansions.set(key, expansion)
        if (node.visits === 0) { leaf = { value: expansion.value, actor, node }; break }
      }
      if (depth === 0) resolveRootMoves(state)
      const choice = select(node, expansion, state, actor)
      if (!choice) {
        if (depth === 0) { worlds[index] = null; statistics.worldsRejected++; return false }
        leaf = { value: exactTerminal(state), actor, node }; statistics.terminalLeaves++; break
      }
      path.push({ node, edge: choice.edge, actor })
      const next = choice.state
      const nextPublic = publicKey(next, checked(next))
      if (entry.tree) {
        const child = `${choice.edge.key}>${nextPublic}#${privatePart(next, 'w')}#${privatePart(next, 'b')}`
        meNode = oppNode = childOf(meNode, child)
      } else {
        const mine = `${nextPublic}#${privatePart(next, me)}`
        meNode = childOf(meNode, actor === me ? `${choice.edge.key}>${mine}` : mine)
        oppNode = childOf(oppNode, actor === me ? nextPublic : `${choice.edge.key}>${nextPublic}`)
      }
      state = next
      statistics.maxDepth = Math.max(statistics.maxDepth, depth + 1)
    }
    statistics.depthTotal += path.length
    const { value: leafValue, actor: leafActor, node: leafNode } = leaf!
    if (leafNode) { leafNode.visits++; leafNode.valueSum += leafValue }
    for (const step of path) {
      const value = step.actor === leafActor ? leafValue : -leafValue
      step.edge.visits++; step.edge.valueSum += value
      step.node.visits++; step.node.valueSum += value
    }
    return true
  }
  function childOf(node: Node, key: string) {
    let child = node.children.get(key)
    if (!child) { child = new Node(); node.children.set(key, child); statistics.nodes++ }
    return child
  }

  const budget = settings.simulations
  let attempts = 0
  while (statistics.simulations < budget && attempts < budget * 4) {
    attempts++
    if (settings.timeMs > 0 && performance.now() - started > settings.timeMs) break
    if (simulate(statistics.simulations % settings.worlds)) statistics.simulations++
  }
  // Root statistics: the searcher's root edges (summed over worlds in PIMC).
  const visits = new Float64Array(options.length), valueSums = new Float64Array(options.length)
  const roots = pimc ? worlds.flatMap(entry => entry?.tree ? [entry.tree] : []) : [meRoot]
  for (const root of roots) options.forEach((option, i) => {
    const edge = root.edges.get(edgeKey(option))
    if (edge) { visits[i] += edge.visits; valueSums[i] += edge.valueSum }
  })
  const q = new Float64Array(options.length)
  let total = 0, weighted = 0
  for (let i = 0; i < options.length; i++) { q[i] = visits[i] > 0 ? valueSums[i] / visits[i] : NaN; total += visits[i]; weighted += valueSums[i] }
  statistics.milliseconds = performance.now() - started
  return { options: [...options], visits, q, priors: rootPriors, value: total > 0 ? weighted / total : rootPrediction.value, networkValue: rootPrediction.value, statistics }
}

/** Index of the most visited root action (ties: higher Q, then higher prior, then option id). */
export function bestIndex(result: SearchResult): number {
  let best = 0
  for (let i = 1; i < result.options.length; i++) {
    const a = result.visits[i], b = result.visits[best]
    if (a > b || (a === b && ((result.q[i] || -2) > (result.q[best] || -2) || ((result.q[i] || -2) === (result.q[best] || -2) &&
      (result.priors[i] > result.priors[best] || (result.priors[i] === result.priors[best] && result.options[i].id < result.options[best].id)))))) best = i
  }
  return best
}

/** Visit distribution with temperature (0 = argmax), as probabilities over root options. */
export function visitPolicy(result: SearchResult, temperature: number): Float64Array {
  const out = new Float64Array(result.options.length)
  if (temperature <= 0) { out[bestIndex(result)] = 1; return out }
  let total = 0
  for (let i = 0; i < out.length; i++) { out[i] = result.visits[i] > 0 ? Math.pow(result.visits[i], 1 / temperature) : 0; total += out[i] }
  if (total <= 0) { out[bestIndex(result)] = 1; return out }
  for (let i = 0; i < out.length; i++) out[i] /= total
  return out
}
