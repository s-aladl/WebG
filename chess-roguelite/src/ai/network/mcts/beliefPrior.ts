import type { Color } from 'chess.js'
import type { GameState } from '../../../game/types.ts'
import { HIDDEN_TYPES, type BeliefPrior, type HiddenType } from './determinize.ts'

/**
 * Fitting the full belief's prior: at logged decisions, the administrator (who
 * sees the whole game) counts the opponent's hidden board artifacts by type,
 * bucketed by round and the opponent's hand size. The result is a population
 * statistic about how players use cards, kept with the model (models/); it carries no
 * information about any particular game's hidden state.
 */
export const ROUND_BUCKETS = [1, 2, 3, 4, 6, 9, 13]
export type PriorAccumulator = { decisions: number[][]; counts: Record<HiddenType, number[][]> }

const grid = () => ROUND_BUCKETS.map(() => [0, 0, 0, 0])
export function emptyAccumulator(): PriorAccumulator {
  return { decisions: grid(), counts: Object.fromEntries(HIDDEN_TYPES.map(type => [type, grid()])) as Record<HiddenType, number[][]> }
}
export function bucketOf(round: number) {
  let bucket = 0
  for (let index = 0; index < ROUND_BUCKETS.length; index++) if (round >= ROUND_BUCKETS[index]) bucket = index
  return bucket
}

/** Record the hidden opponent artifacts `viewer` faces in a real (administrative) state. */
export function accumulate(accumulator: PriorAccumulator, state: GameState, viewer: Color) {
  const opponent = viewer === 'w' ? 'b' : 'w'
  const bucket = bucketOf(state.round.currentRound), hand = Math.min(3, state.hands[opponent].length)
  accumulator.decisions[bucket][hand]++
  for (const category of ['tiles', 'pieces'] as const) for (const card of Object.values(state.artifacts[category])) {
    if (!card || card.owner !== opponent) continue
    const type = card.definition.id as HiddenType
    if (accumulator.counts[type]) accumulator.counts[type][bucket][hand]++
  }
}

export function mergeAccumulators(target: PriorAccumulator, source: PriorAccumulator) {
  source.decisions.forEach((row, b) => row.forEach((value, h) => { target.decisions[b][h] += value }))
  for (const type of HIDDEN_TYPES) source.counts[type].forEach((row, b) => row.forEach((value, h) => { target.counts[type][b][h] += value }))
  return target
}

/** Mean counts per bucket, shrunk toward the type's overall mean with `strength` pseudo-decisions. */
export function finalizePrior(accumulator: PriorAccumulator, source: string, strength = 20): BeliefPrior {
  const total = accumulator.decisions.flat().reduce((sum, value) => sum + value, 0)
  const lambda = {} as Record<HiddenType, number[][]>
  for (const type of HIDDEN_TYPES) {
    const overall = total ? accumulator.counts[type].flat().reduce((sum, value) => sum + value, 0) / total : 0
    lambda[type] = accumulator.decisions.map((row, b) => row.map((decisions, h) =>
      +((accumulator.counts[type][b][h] + strength * overall) / (decisions + strength)).toFixed(4)))
  }
  return { format: 'wildcard-belief-prior', version: 1, roundBuckets: [...ROUND_BUCKETS], lambda, source: `${source}; ${total} decisions` }
}

export function parsePrior(value: unknown): BeliefPrior {
  const prior = value as BeliefPrior
  if (prior?.format !== 'wildcard-belief-prior' || prior.version !== 1 || !Array.isArray(prior.roundBuckets)) throw new Error('Not a belief prior file.')
  for (const type of HIDDEN_TYPES) {
    const rows = prior.lambda?.[type]
    if (!Array.isArray(rows) || rows.length !== prior.roundBuckets.length || rows.some(row => row.length !== 4 || row.some(v => !(v >= 0 && Number.isFinite(v))))) {
      throw new Error(`Belief prior lambda for ${type} is invalid.`)
    }
  }
  return prior
}
