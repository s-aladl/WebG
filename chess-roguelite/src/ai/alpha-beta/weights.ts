import { FEATURES, FEATURE_VERSION, type FeatureName } from './features.ts'

export type Weights = Readonly<Record<FeatureName, number>>

/** Generation-0 evaluation in centipawns: conventional chess values plus modest,
 * hand-set artifact terms. Training replaces these with outcome-fitted weights. */
export const DEFAULT_WEIGHTS: Weights = {
  pawn: 100, knight: 310, bishop: 330, rook: 500, queen: 900,
  pawn_advance: 20, passed_pawn: 25, piece_centre: 15, bishop_pair: 30, rook_open_file: 15,
  king_shield: 10, king_pressure: 8, endgame_king: 30, mating_net: 80,
  hanging_waiting: 80, hanging_moving: -15, in_check: -20, tempo: 10,
  phoenix: 25, attachments: 15, traps: 10, rescue: 25, bomb_pressure: 40, immobilized: 15, walls: 5, mimic: 0,
}

/** Weights shipped for play (the latest gated training champion; see docs/ai.md). */
export const TRAINED_WEIGHTS: Weights = DEFAULT_WEIGHTS

/** Serialized checkpoint. Extra metadata (generation, fit, gate...) is allowed. */
export type WeightsFile = { format: 'chess-roguelite-eval'; featureVersion: number; features: readonly string[]; weights: Record<string, number>; [key: string]: unknown }

export function toWeightsFile(weights: Weights, metadata: Record<string, unknown> = {}): WeightsFile {
  return { format: 'chess-roguelite-eval', featureVersion: FEATURE_VERSION, features: [...FEATURES], weights: { ...weights }, ...metadata }
}

export function parseWeights(value: unknown): Weights {
  const file = value as Partial<WeightsFile> | null
  if (!file || file.format !== 'chess-roguelite-eval') throw new Error('Not a chess-roguelite evaluation checkpoint.')
  if (file.featureVersion !== FEATURE_VERSION || JSON.stringify(file.features) !== JSON.stringify(FEATURES)) {
    throw new Error(`Checkpoint feature schema is incompatible with version ${FEATURE_VERSION}.`)
  }
  const weights = {} as Record<FeatureName, number>
  for (const name of FEATURES) {
    const weight = file.weights?.[name]
    if (typeof weight !== 'number' || !Number.isFinite(weight)) throw new Error(`Checkpoint weight ${name} must be finite.`)
    weights[name] = weight
  }
  return weights
}

export function evaluateFeatures(values: ArrayLike<number>, weights: Weights): number {
  let score = 0
  for (let index = 0; index < FEATURES.length; index++) score += values[index] * weights[FEATURES[index]]
  return score
}
