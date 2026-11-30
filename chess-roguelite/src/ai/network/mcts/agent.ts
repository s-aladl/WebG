import type { Agent } from '../../../simulation/agents.ts'
import type { ActionOption, Observation } from '../../../simulation/protocol.ts'
import type { BeliefPrior } from './determinize.ts'
import type { Evaluator } from './evaluator.ts'
import { bestIndex, DEFAULT_MCTS, searchObservation, validateSettings, type MctsSettings, type SearchResult } from './ismcts.ts'
import { seededRandom } from './random.ts'

export type MctsAgent = Agent & { settings: MctsSettings; lastSearch: SearchResult | null
  statistics: { decisions: number; searches: number; simulations: number; evaluations: number; nodes: number; milliseconds: number; depthTotal: number } }

/** Options a seat may choose: its visible proposals (minus rejections), never controls. */
export function playable(observation: Observation, proposals: readonly ActionOption[]) {
  if (observation.result.terminal || observation.viewer !== observation.toPlay) return []
  const visible = new Set(observation.actionCandidates.map(action => action.id))
  return proposals.filter(action => visible.has(action.id) && action.kind !== 'lock' && action.kind !== 'resign')
}

/**
 * The ISMCTS player for one seat. It sees only its private observation and its
 * visible proposals, and picks the most-visited root action (no exploration noise).
 * Reproducible for a fixed seed when `timeMs` is 0.
 */
export function createMctsAgent({ evaluator, settings: overrides = {}, prior = null, seed = 'mcts' }:
  { evaluator: Evaluator; settings?: Partial<MctsSettings>; prior?: BeliefPrior | null; seed?: string }): MctsAgent {
  const settings = validateSettings({ ...DEFAULT_MCTS, ...overrides })
  const random = seededRandom(seed)
  const statistics = { decisions: 0, searches: 0, simulations: 0, evaluations: 0, nodes: 0, milliseconds: 0, depthTotal: 0 }
  const agent: MctsAgent = {
    name: `mcts-${settings.mode}`, settings, statistics, lastSearch: null,
    choose(observation, proposals = observation.actionCandidates) {
      statistics.decisions++
      const allowed = playable(observation, proposals)
      agent.lastSearch = null
      if (!allowed.length) return null
      if (allowed.length === 1) return allowed[0].id
      const result = searchObservation(observation, allowed, evaluator, settings, { random, seed: `${seed}:${statistics.decisions}`, prior })
      agent.lastSearch = result
      statistics.searches++
      statistics.simulations += result.statistics.simulations
      statistics.evaluations += result.statistics.evaluations
      statistics.nodes += result.statistics.nodes
      statistics.milliseconds += result.statistics.milliseconds
      statistics.depthTotal += result.statistics.depthTotal
      return result.options[bestIndex(result)].id
    },
  }
  return agent
}

/** Configuration A: the network's policy alone (highest prior among visible proposals). */
export function createNetworkAgent(evaluator: Evaluator): Agent {
  return {
    name: 'network',
    choose(observation, proposals = observation.actionCandidates) {
      const allowed = playable(observation, proposals)
      if (allowed.length <= 1) return allowed[0]?.id ?? null
      const { priors } = evaluator.evaluate(observation, allowed)
      let best = 0
      for (let i = 1; i < allowed.length; i++) if (priors[i] > priors[best] || (priors[i] === priors[best] && allowed[i].id < allowed[best].id)) best = i
      return allowed[best].id
    },
  }
}

const NUMERIC: Record<string, keyof MctsSettings> = { sims: 'simulations', c: 'cPuct', worlds: 'worlds', fpu: 'fpuReduction', cap: 'maxTurns', ms: 'timeMs', noise: 'dirichletEpsilon', alpha: 'dirichletAlpha', pt: 'policyTemperature' }
/** `sims=128,worlds=8,belief=full,mode=ismcts,c=1.5,fpu=0.25,cap=200,ms=0` -> settings. */
export function parseMctsOptions(options: string): Partial<MctsSettings> {
  const settings: Partial<MctsSettings> = {}
  for (const pair of options.split(',').filter(Boolean)) {
    const [key, value] = pair.split('=')
    if (key === 'belief') settings.belief = value as MctsSettings['belief']
    else if (key === 'mode') settings.mode = value as MctsSettings['mode']
    else if (NUMERIC[key]) {
      const number = Number(value)
      if (!Number.isFinite(number)) throw new RangeError(`Invalid MCTS option ${pair}.`)
      ;(settings as Record<string, number>)[NUMERIC[key]] = number
    } else throw new RangeError(`Unknown MCTS option ${key}.`)
  }
  return settings
}
