import type { Color } from 'chess.js'
import type { GameState } from '../../../game/types.ts'
import { privateObservation } from '../../../simulation/environment.ts'
import type { ActionOption, MatchResult, Observation } from '../../../simulation/protocol.ts'
import { ACTION_SIZE, COMPACT_ACTION_BYTES, compactAction, encodeObservation, expandAction, nonzeroIndices, OBSERVATION_SIZE, type EncodableObservation } from '../encoding.ts'
import { softmax, type PolicyValueNetwork } from '../inference.ts'

/** Priors over the given options and the actor's value in [-1, 1]. */
export type Prediction = { priors: Float64Array; value: number }

/**
 * Leaf evaluation for search. Evaluators see only the acting player's private
 * observation (built through the shared allowlist), so a determinization's hidden
 * samples for the other player never enter the input.
 */
export interface Evaluator {
  readonly name: string
  evaluate(observation: EncodableObservation, options: readonly ActionOption[]): Prediction
  readonly statistics: { evaluations: number; cacheHits: number; milliseconds: number }
}

const ONGOING: MatchResult = { terminal: false, terminated: false, truncated: false, winner: null, reason: null, rewards: { w: 0, b: 0 } }
const NO_CANDIDATES = () => []

/** `actor`'s private observation of a (hypothetical) state, without action candidates. */
export function observationOf(state: GameState, actor: Color, check: boolean): Observation {
  return privateObservation(state, actor, { result: ONGOING, check, candidates: NO_CANDIDATES })
}

/** Uniform priors and a neutral value: search without a network (tests, ablations). */
export function uniformEvaluator(): Evaluator {
  const statistics = { evaluations: 0, cacheHits: 0, milliseconds: 0 }
  return { name: 'uniform', statistics, evaluate: (_, options) => { statistics.evaluations++; return { priors: new Float64Array(options.length).fill(1 / Math.max(1, options.length)), value: 0 } } }
}

/**
 * Network evaluator with an LRU cache keyed by the exact encoded input (observation
 * features plus action features), so cached results are identical to recomputation
 * and can never mix information sets.
 */
export function networkEvaluator(network: PolicyValueNetwork, { cacheSize = 20000 }: { cacheSize?: number } = {}): Evaluator & { network: PolicyValueNetwork } {
  const statistics = { evaluations: 0, cacheHits: 0, milliseconds: 0 }
  const dense = new Float32Array(OBSERVATION_SIZE)
  const record = new Uint8Array(COMPACT_ACTION_BYTES)
  const cache = new Map<string, Prediction>()
  return {
    name: 'network', network, statistics,
    evaluate(observation, options) {
      const started = performance.now()
      encodeObservation(observation, dense)
      const nonzero = nonzeroIndices(dense)
      const actions = new Float32Array(options.length * ACTION_SIZE)
      const parts: string[] = []
      for (let a = 0; a < options.length; a++) {
        compactAction(options[a], observation.viewer, record)
        expandAction(record, 0, actions, a * ACTION_SIZE)
        parts.push(String.fromCharCode(...record))
      }
      let key = ''
      if (cacheSize > 0) {
        const values: string[] = []
        for (const index of nonzero) values.push(`${index}:${dense[index]}`)
        key = `${values.join(',')}|${parts.join('')}`
        const hit = cache.get(key)
        if (hit) {
          cache.delete(key); cache.set(key, hit)
          statistics.cacheHits++
          statistics.milliseconds += performance.now() - started
          return hit
        }
      }
      const { logits, value } = network.evaluate(dense, nonzero, actions, options.length)
      const prediction = { priors: softmax(logits), value }
      if (cacheSize > 0) {
        cache.set(key, prediction)
        if (cache.size > cacheSize) cache.delete(cache.keys().next().value!)
      }
      statistics.evaluations++
      statistics.milliseconds += performance.now() - started
      return prediction
    },
  }
}
