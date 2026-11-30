import type { Color } from 'chess.js'
import type { GameState } from '../../game/types.ts'
import { HeadlessGame } from '../../simulation/environment.ts'
import type { ActionOption, MatchResult, Observation } from '../../simulation/protocol.ts'
import { playable } from './mcts/agent.ts'
import { accumulate, type PriorAccumulator } from './mcts/beliefPrior.ts'
import type { BeliefPrior } from './mcts/determinize.ts'
import type { Evaluator } from './mcts/evaluator.ts'
import { DEFAULT_MCTS, searchObservation, visitPolicy, type MctsSettings } from './mcts/ismcts.ts'
import { sampleIndex, seededRandom } from './mcts/random.ts'
import { COMPACT_ACTION_BYTES, compactAction, encodeObservation, nonzeroIndices, OBSERVATION_SIZE } from './encoding.ts'

/**
 * One AlphaZero self-play game: the same network searches for both seats, each
 * from its own private observation. Every searched decision records the
 * searcher's encoded observation, its visible proposals, the normalized root
 * visit distribution and the acting player; when the game ends, each sample gets
 * the outcome for that player (+1 win, 0 draw or cap, -1 loss). No captures,
 * material or artifact use are rewarded.
 */
export type SelfPlaySettings = {
  search: MctsSettings
  /** Completed turns played with temperature 1 (sampling by visits); argmax after. */
  temperatureTurns: number
  /** Playout cap randomization (KataGo): probability of a full, recorded search. 1 = always. */
  fullSearchProbability: number
  /** Simulations of the fast, unrecorded searches when fullSearchProbability < 1. */
  fastSimulations: number
  /** Resign when the root value stays below -threshold for two consecutive own searches (0 = never). */
  resignThreshold: number
  /** Fraction of games where resignation is disabled, to measure false resignations. */
  resignCheckFraction: number
  maxTurns: number
  maxActions: number
}
export const DEFAULT_SELF_PLAY: SelfPlaySettings = {
  search: { ...DEFAULT_MCTS, dirichletEpsilon: 0.25 }, temperatureTurns: 16, fullSearchProbability: 1, fastSimulations: 32,
  resignThreshold: 0, resignCheckFraction: 0.1, maxTurns: 200, maxActions: 1200,
}

export type Sample = {
  player: Color; phase: 'artifact' | 'move'; turn: number
  indices: Uint16Array; values: Float32Array
  actions: Uint8Array // count * COMPACT_ACTION_BYTES
  policy: Float32Array
  value: number // outcome for `player`, filled at game end
  rootValue: number
}
export type SelfPlayGame = {
  seed: string; result: MatchResult; turns: number; actions: number; invalidActions: number
  resigned: Color | null; wouldResign: { w: boolean; b: boolean } | null
  samples: Sample[]; searches: number; simulations: number; evaluations: number; searchMs: number; nodes: number
}

/**
 * A teacher game for supervised distillation: `teacher` (any agent, e.g. the alpha-beta
 * AI) plays both seats from private observations. Every decision with a choice records
 * the observation, the proposals and a one-hot target on the teacher's choice; values are
 * the game outcome for the acting player. The first `randomTurns` completed turns use a
 * seeded random proposal instead (not recorded), so openings differ between games.
 */
export function playTeacherGame({ seed, teacher, randomTurns = 4, maxTurns = 200, maxActions = 1200 }: {
  seed: string; teacher: Record<Color, { choose(observation: Observation, proposals?: readonly ActionOption[]): string | null }>
  randomTurns?: number; maxTurns?: number; maxActions?: number
}): SelfPlayGame {
  const random = seededRandom(`${seed}:teacher`)
  const game = new HeadlessGame({ seed, maxTurns, maxActions })
  const samples: Sample[] = []
  let rejected = new Set<string>()
  const started = performance.now()
  while (!game.result().terminal) {
    const player = game.currentPlayer()
    const observation = game.observe(player)
    const proposals = playable(observation, observation.actionCandidates.filter(action => !rejected.has(action.id)))
    let choice = proposals[0]?.id ?? 'v1:skip'
    if (proposals.length > 1) {
      if (observation.completedTurns < randomTurns) choice = proposals[Math.floor(random() * proposals.length)].id
      else {
        choice = teacher[player].choose(observation, proposals) ?? proposals[0].id
        const index = proposals.findIndex(option => option.id === choice)
        if (index >= 0) samples.push(encodeSample(observation, proposals, proposals.map((_, i) => i === index ? 1 : 0), 0))
      }
    }
    const step = game.step(choice, player)
    if (step.accepted) rejected = new Set()
    else rejected.add(choice)
  }
  const result = game.result()
  for (const sample of samples) sample.value = result.winner ? (result.winner === sample.player ? 1 : -1) : 0
  const statistics = game.statistics()
  return { seed, result, turns: statistics.completedTurns, actions: statistics.actions, invalidActions: statistics.invalidActions,
    resigned: null, wouldResign: null, samples, searches: samples.length, simulations: 0, evaluations: 0, searchMs: performance.now() - started, nodes: 0 }
}

export function encodeSample(observation: Observation, options: readonly ActionOption[], policy: ArrayLike<number>, rootValue: number): Sample {
  const dense = encodeObservation(observation, new Float32Array(OBSERVATION_SIZE))
  const indices = nonzeroIndices(dense)
  const actions = new Uint8Array(options.length * COMPACT_ACTION_BYTES)
  options.forEach((option, i) => compactAction(option, observation.viewer, actions, i * COMPACT_ACTION_BYTES))
  return { player: observation.viewer, phase: observation.phase, turn: observation.completedTurns, indices, values: Float32Array.from(indices, index => dense[index]),
    actions, policy: Float32Array.from(policy), value: 0, rootValue }
}

export function playSelfPlayGame({ seed, evaluator, settings = DEFAULT_SELF_PLAY, prior = null, priorAccumulator, initialState }: {
  seed: string; evaluator: Evaluator; settings?: SelfPlaySettings; prior?: BeliefPrior | null; priorAccumulator?: PriorAccumulator
  /** Trusted scenario start (tests); its seed must equal `seed`. */
  initialState?: GameState
}): SelfPlayGame {
  const random = seededRandom(`${seed}:selfplay`)
  const game = new HeadlessGame({ seed, maxTurns: settings.maxTurns, maxActions: settings.maxActions, ...(initialState ? { initialState } : {}) })
  const samples: Sample[] = []
  const stats = { searches: 0, simulations: 0, evaluations: 0, searchMs: 0, nodes: 0 }
  const resignEnabled = settings.resignThreshold > 0 && random() >= settings.resignCheckFraction
  const wouldResign = settings.resignThreshold > 0 && !resignEnabled ? { w: false, b: false } : null
  const lowStreak = { w: 0, b: 0 }
  let rejected = new Set<string>()
  let resigned: Color | null = null
  let decision = 0
  while (!game.result().terminal) {
    const player = game.currentPlayer()
    const observation = game.observe(player)
    const proposals = playable(observation, observation.actionCandidates.filter(action => !rejected.has(action.id)))
    let choice: string
    if (proposals.length === 0) choice = 'v1:skip'
    else if (proposals.length === 1) choice = proposals[0].id
    else {
      const full = settings.fullSearchProbability >= 1 || random() < settings.fullSearchProbability
      const search: MctsSettings = full ? settings.search : { ...settings.search, simulations: settings.fastSimulations, dirichletEpsilon: 0 }
      const result = searchObservation(observation, proposals, evaluator, search, { random, seed: `${seed}:${decision++}`, prior })
      stats.searches++; stats.simulations += result.statistics.simulations; stats.evaluations += result.statistics.evaluations
      stats.searchMs += result.statistics.milliseconds; stats.nodes += result.statistics.nodes
      if (full) {
        samples.push(encodeSample(observation, result.options, visitPolicy(result, 1), result.value))
        if (priorAccumulator) accumulate(priorAccumulator, game.adminState(), player)
      }
      const temperature = observation.completedTurns < settings.temperatureTurns ? 1 : 0
      choice = result.options[sampleIndex(visitPolicy(result, temperature), random)].id
      if (settings.resignThreshold > 0) {
        lowStreak[player] = result.value < -settings.resignThreshold ? lowStreak[player] + 1 : 0
        if (lowStreak[player] >= 2) {
          if (resignEnabled) { resigned = player; break }
          if (wouldResign) wouldResign[player] = true
        }
      }
    }
    const step = game.step(choice, player)
    if (step.accepted) rejected = new Set()
    else rejected.add(choice)
  }
  let result = game.result()
  if (resigned) {
    const winner: Color = resigned === 'w' ? 'b' : 'w'
    result = { terminal: true, terminated: true, truncated: false, winner, reason: 'resignation', rewards: { w: winner === 'w' ? 1 : -1, b: winner === 'b' ? 1 : -1 } }
  }
  for (const sample of samples) sample.value = result.winner ? (result.winner === sample.player ? 1 : -1) : 0
  const statistics = game.statistics()
  return { seed, result, turns: statistics.completedTurns, actions: statistics.actions, invalidActions: statistics.invalidActions,
    resigned, wouldResign, samples, ...stats }
}
