import type { Color } from 'chess.js'
import type { GameState } from '../game/types.ts'
import { createHeuristicAgent, createRandomAgent, type Agent } from '../simulation/agents.ts'
import { HeadlessGame } from '../simulation/environment.ts'
import type { MatchResult, Observation } from '../simulation/protocol.ts'
import { createMctsAgent, createNetworkAgent, parseMctsOptions } from './network/mcts/agent.ts'
import type { BeliefPrior } from './network/mcts/determinize.ts'
import { networkEvaluator } from './network/mcts/evaluator.ts'
import type { PolicyValueNetwork } from './network/inference.ts'
import { createSearchAgent, DEFAULT_SEARCH } from './alpha-beta/search.ts'
import type { Weights } from './alpha-beta/weights.ts'

/**
 * Agent specification strings, shared by the arena, training and workers:
 *   random | heuristic | search[:nodes=600,depth=4,quiescence=4,cards=5,prior=25,ms=0]
 *   net (the network's policy, no search) | mcts[:sims=128,worlds=8,belief=full,mode=ismcts|pimc,c=1.5,fpu=0.25,cap=200,ms=0]
 * `weights` (alpha-beta evaluation) and the network/belief prior are passed separately.
 */
export type AgentSpec = string
export type SeatAgent = Agent
export type AgentResources = { network?: PolicyValueNetwork; prior?: BeliefPrior | null }

export function createAgent(spec: AgentSpec, seed: string, weights?: Weights, resources: AgentResources = {}): SeatAgent {
  const [kind, options = ''] = spec.split(':', 2)
  if (kind === 'net' || kind === 'mcts') {
    if (!resources.network) throw new RangeError(`${kind} agents need a network file.`)
    const evaluator = networkEvaluator(resources.network)
    if (kind === 'net') { if (options) throw new RangeError('net takes no options.'); return createNetworkAgent(evaluator) }
    return createMctsAgent({ evaluator, settings: parseMctsOptions(options), prior: resources.prior ?? null, seed })
  }
  const values = Object.fromEntries(options.split(',').filter(Boolean).map(pair => {
    const [key, value] = pair.split('=')
    const number = Number(value)
    if (!key || !Number.isFinite(number)) throw new RangeError(`Invalid agent option ${pair} in ${spec}.`)
    return [key, number]
  }))
  const allowed = (keys: string[]) => { for (const key of Object.keys(values)) if (!keys.includes(key)) throw new RangeError(`Unknown option ${key} for ${kind}.`) }
  if (kind === 'random') { allowed([]); return createRandomAgent(seed) }
  if (kind === 'heuristic') { allowed([]); return createHeuristicAgent(seed) }
  if (kind === 'search') {
    allowed(['nodes', 'depth', 'quiescence', 'cards', 'prior', 'ms'])
    const names: Record<string, keyof typeof DEFAULT_SEARCH> = { nodes: 'nodes', depth: 'maxDepth', quiescence: 'quiescence', cards: 'cardOptions', prior: 'cardPrior', ms: 'timeMs' }
    return createSearchAgent({ ...Object.fromEntries(Object.entries(values).map(([key, value]) => [names[key], value])), weights: weights ?? DEFAULT_SEARCH.weights })
  }
  throw new RangeError(`Unknown agent ${kind}. Use random, heuristic, search, net or mcts.`)
}

export type MatchOptions = {
  seed: string
  agents: Record<Color, SeatAgent>
  maxTurns?: number
  maxActions?: number
  initialState?: GameState
  /** Called at the start of every completed turn with each player's private observation. */
  onTurnStart?: (observations: Record<Color, Observation>) => void
  /** Probability per decision of replacing a seat's choice with a random visible proposal (data diversity). */
  exploration?: Partial<Record<Color, number>>
  random?: () => number
}
/** `latency`: each seat's per-decision wall time in ms (exploration moves excluded). */
export type MatchOutcome = { result: MatchResult; completedTurns: number; actions: number; invalidActions: number; latency: Record<Color, number[]> }

/** Plays one match through private observations; each seat sees only its own view
 * and its own rejected proposals. Seats never receive the exact legality oracle. */
export function playMatch({ seed, agents, maxTurns = 120, maxActions = 600, initialState, onTurnStart, exploration = {}, random = Math.random }: MatchOptions): MatchOutcome {
  const game = new HeadlessGame({ seed, maxTurns, maxActions, ...(initialState ? { initialState } : {}) })
  let rejected = new Set<string>()
  let turn = -1
  const latency: Record<Color, number[]> = { w: [], b: [] }
  while (!game.result().terminal) {
    const player = game.currentPlayer()
    const observation = game.observe(player)
    if (onTurnStart && observation.completedTurns !== turn) {
      turn = observation.completedTurns
      onTurnStart({ w: player === 'w' ? observation : game.observe('w'), b: player === 'b' ? observation : game.observe('b') })
    }
    const proposals = observation.actionCandidates.filter(action => !rejected.has(action.id))
    let choice: string | null
    if ((exploration[player] ?? 0) > 0 && proposals.length && random() < exploration[player]!) {
      const playable = proposals.filter(action => action.kind !== 'lock' && action.kind !== 'resign')
      choice = playable.length ? playable[Math.floor(random() * playable.length)].id : null
    } else {
      const started = performance.now()
      choice = agents[player].choose(observation, proposals)
      latency[player].push(performance.now() - started)
    }
    const step = game.step(choice ?? 'v1:skip', player)
    if (step.accepted) rejected = new Set()
    else if (choice) rejected.add(choice)
  }
  const statistics = game.statistics()
  return { result: game.result(), completedTurns: statistics.completedTurns, actions: statistics.actions, invalidActions: statistics.invalidActions, latency }
}
