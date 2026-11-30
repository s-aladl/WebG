import { ACTION_SIZE, FEATURE_VERSION, OBSERVATION_SIZE } from './encoding.ts'

/**
 * Policy/value network inference, browser- and Node-safe, no dependencies. The
 * architecture is the original PPO `PolicyValueNet` (467,714 parameters at hidden
 * width 128), trained in PyTorch (training/alphazero/model.py):
 *
 *   s      = tanh(W2 tanh(W1 x + b1) + b2)                 state embedding
 *   e_a    = W4 tanh(W3 [a; context(x, a)] + b3) + b4        action embedding
 *   logit  = s·e_a / sqrt(H) + wb·e_a + bb                   one logit per proposal
 *   value  = tanh(wv·s + bv)                                  actor's expected outcome
 *
 * Two exact rewrites make inference cheap: the observation is sparse (about 60 of
 * 3,337 inputs are non-zero), so the first layer sums only those columns; and the
 * action head is linear after its hidden layer, so logit = h_a·u + c with
 * u = W4ᵀ(s/√H + wb) computed once per position instead of once per action.
 */
export const NETWORK_FORMAT = 'wildcard-chess-net'
const MAGIC = 0x4e4e4357 // 'WCNN' little-endian
export const CONTEXT_SIZE = 16

export type NetworkHeader = {
  format: typeof NETWORK_FORMAT
  version: 1
  featureVersion: number
  observationSize: number
  actionSize: number
  hidden: number
  contextFeatures: boolean
  valueActivation: 'tanh' | 'linear'
  parameters: number
  tensors: { name: string; shape: number[]; offset: number; length: number }[]
  metadata?: Record<string, unknown>
}

type Tensors = Record<string, Float32Array>
const TENSORS = ['state_encoder.0.weight', 'state_encoder.0.bias', 'state_encoder.2.weight', 'state_encoder.2.bias',
  'action_encoder.0.weight', 'action_encoder.0.bias', 'action_encoder.2.weight', 'action_encoder.2.bias',
  'action_bias.weight', 'action_bias.bias', 'value_head.weight', 'value_head.bias'] as const

/** Parse a `.wcnet` file: 'WCNN', uint32 header length, JSON header, float32 data (4-byte aligned). */
export function parseNetworkFile(bytes: ArrayBuffer | Uint8Array): { header: NetworkHeader; tensors: Tensors } {
  const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
  const data = new DataView(view.buffer, view.byteOffset, view.byteLength)
  if (view.byteLength < 8 || data.getUint32(0, true) !== MAGIC) throw new Error('Not a wildcard-chess network file.')
  const length = data.getUint32(4, true)
  const header = JSON.parse(new TextDecoder().decode(view.subarray(8, 8 + length))) as NetworkHeader
  if (header.format !== NETWORK_FORMAT || header.version !== 1) throw new Error('Unsupported network file format.')
  if (header.featureVersion !== FEATURE_VERSION || header.observationSize !== OBSERVATION_SIZE || header.actionSize !== ACTION_SIZE) {
    throw new Error(`Network feature schema is incompatible with feature version ${FEATURE_VERSION}.`)
  }
  const start = Math.ceil((8 + length) / 4) * 4
  const tensors: Tensors = {}
  for (const tensor of header.tensors) {
    const begin = view.byteOffset + start + tensor.offset
    if (tensor.offset % 4 || start + tensor.offset + tensor.length * 4 > view.byteLength) throw new Error(`Tensor ${tensor.name} is out of bounds.`)
    // Copy so the tensor is aligned and independent of the source buffer.
    tensors[tensor.name] = new Float32Array(view.buffer.slice(begin, begin + tensor.length * 4))
  }
  return { header, tensors }
}

export type Evaluation = { logits: Float64Array; value: number }

export class PolicyValueNetwork {
  readonly header: NetworkHeader
  readonly hidden: number
  readonly contextFeatures: boolean
  readonly parameters: number
  readonly #state1T: Float32Array   // [OBSERVATION_SIZE][H], transposed for sparse column sums
  readonly #state1Bias: Float32Array
  readonly #state2: Float32Array    // [H][H] (out, in)
  readonly #state2Bias: Float32Array
  readonly #action1T: Float32Array  // [ACTION_SIZE + CONTEXT][H]
  readonly #action1Bias: Float32Array
  readonly #action2: Float32Array   // [H][H] (out, in)
  readonly #action2Bias: Float32Array
  readonly #biasWeight: Float32Array
  readonly #biasBias: number
  readonly #valueWeight: Float32Array
  readonly #valueBias: number
  readonly #tanhValue: boolean
  /** Hidden action activations by exact input bits: the same move (with the same board
   * context) recurs across tree nodes and positions; cached values are bit-identical. */
  readonly #hiddenCache = new Map<string, Float64Array>()
  readonly #hiddenCacheSize: number
  /** Inference counters, for throughput reports. */
  readonly statistics = { evaluations: 0, actions: 0, actionCacheHits: 0 }

  constructor(file: ArrayBuffer | Uint8Array | { header: NetworkHeader; tensors: Tensors }, { actionCacheSize = 50000 }: { actionCacheSize?: number } = {}) {
    const { header, tensors } = file instanceof ArrayBuffer || file instanceof Uint8Array ? parseNetworkFile(file) : file
    this.#hiddenCacheSize = actionCacheSize
    this.header = header
    const H = this.hidden = header.hidden
    this.contextFeatures = header.contextFeatures
    const actionInputs = ACTION_SIZE + (header.contextFeatures ? CONTEXT_SIZE : 0)
    const expected: Record<string, number> = {
      'state_encoder.0.weight': H * OBSERVATION_SIZE, 'state_encoder.0.bias': H, 'state_encoder.2.weight': H * H, 'state_encoder.2.bias': H,
      'action_encoder.0.weight': H * actionInputs, 'action_encoder.0.bias': H, 'action_encoder.2.weight': H * H, 'action_encoder.2.bias': H,
      'action_bias.weight': H, 'action_bias.bias': 1, 'value_head.weight': H, 'value_head.bias': 1,
    }
    for (const name of TENSORS) {
      if (tensors[name]?.length !== expected[name]) throw new Error(`Network tensor ${name} has the wrong size.`)
      for (const value of tensors[name]) if (!Number.isFinite(value)) throw new Error(`Network tensor ${name} is not finite.`)
    }
    this.parameters = TENSORS.reduce((sum, name) => sum + expected[name], 0)
    this.#state1T = transpose(tensors['state_encoder.0.weight'], H, OBSERVATION_SIZE)
    this.#state1Bias = tensors['state_encoder.0.bias']
    this.#state2 = tensors['state_encoder.2.weight']
    this.#state2Bias = tensors['state_encoder.2.bias']
    this.#action1T = transpose(tensors['action_encoder.0.weight'], H, actionInputs)
    this.#action1Bias = tensors['action_encoder.0.bias']
    this.#action2 = tensors['action_encoder.2.weight']
    this.#action2Bias = tensors['action_encoder.2.bias']
    this.#biasWeight = tensors['action_bias.weight']
    this.#biasBias = tensors['action_bias.bias'][0]
    this.#valueWeight = tensors['value_head.weight']
    this.#valueBias = tensors['value_head.bias'][0]
    this.#tanhValue = header.valueActivation === 'tanh'
  }

  /**
   * Logits for each action (39-feature vectors, concatenated) and the actor's value.
   * `observation` is the dense encoded vector and `nonzero` its non-zero indices.
   */
  evaluate(observation: Float32Array, nonzero: ArrayLike<number>, actions: Float32Array, count: number): Evaluation {
    const H = this.hidden
    this.statistics.evaluations++
    this.statistics.actions += count
    // State encoder.
    const first = new Float64Array(H)
    for (let j = 0; j < H; j++) first[j] = this.#state1Bias[j]
    for (let n = 0; n < nonzero.length; n++) {
      const index = nonzero[n], x = observation[index], base = index * H
      for (let j = 0; j < H; j++) first[j] += x * this.#state1T[base + j]
    }
    for (let j = 0; j < H; j++) first[j] = Math.tanh(first[j])
    const state = new Float64Array(H)
    for (let i = 0; i < H; i++) {
      let sum = this.#state2Bias[i]
      const base = i * H
      for (let j = 0; j < H; j++) sum += this.#state2[base + j] * first[j]
      state[i] = Math.tanh(sum)
    }
    let valueSum = this.#valueBias
    for (let j = 0; j < H; j++) valueSum += this.#valueWeight[j] * state[j]
    const value = this.#tanhValue ? Math.tanh(valueSum) : valueSum
    // Fold the linear action head: logit = h·u + c.
    const scale = 1 / Math.sqrt(H)
    const g = new Float64Array(H)
    let c = this.#biasBias
    for (let i = 0; i < H; i++) { g[i] = state[i] * scale + this.#biasWeight[i]; c += this.#action2Bias[i] * g[i] }
    const u = new Float64Array(H)
    for (let i = 0; i < H; i++) {
      const gi = g[i], base = i * H
      for (let j = 0; j < H; j++) u[j] += gi * this.#action2[base + j]
    }
    const logits = new Float64Array(count)
    const inputs = new Float32Array(ACTION_SIZE + CONTEXT_SIZE)
    const bits = new Uint16Array(inputs.buffer)
    const width = this.contextFeatures ? ACTION_SIZE + CONTEXT_SIZE : ACTION_SIZE
    for (let a = 0; a < count; a++) {
      inputs.set(actions.subarray(a * ACTION_SIZE, (a + 1) * ACTION_SIZE), 0)
      if (this.contextFeatures) actionContext(observation, inputs, ACTION_SIZE)
      const hidden = this.#hidden(inputs, bits, width)
      let logit = c
      for (let j = 0; j < H; j++) logit += hidden[j] * u[j]
      logits[a] = logit
    }
    return { logits, value }
  }

  /** tanh(W3 x + b3) for one action input, from the cache when the exact input recurs. */
  #hidden(inputs: Float32Array, bits: Uint16Array, width: number): Float64Array {
    const key = this.#hiddenCacheSize > 0 ? String.fromCharCode.apply(null, bits as unknown as number[]) : ''
    const cached = key ? this.#hiddenCache.get(key) : undefined
    if (cached) { this.statistics.actionCacheHits++; return cached }
    const H = this.hidden
    const hidden = new Float64Array(H)
    for (let j = 0; j < H; j++) hidden[j] = this.#action1Bias[j]
    for (let k = 0; k < width; k++) {
      const x = inputs[k]
      if (x === 0) continue
      const base = k * H
      for (let j = 0; j < H; j++) hidden[j] += x * this.#action1T[base + j]
    }
    for (let j = 0; j < H; j++) hidden[j] = Math.tanh(hidden[j])
    if (key) {
      this.#hiddenCache.set(key, hidden)
      if (this.#hiddenCache.size > this.#hiddenCacheSize) this.#hiddenCache.delete(this.#hiddenCache.keys().next().value!)
    }
    return hidden
  }
}

function transpose(matrix: Float32Array, rows: number, columns: number): Float32Array {
  const out = new Float32Array(rows * columns)
  for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) out[c * rows + r] = matrix[r * columns + c]
  return out
}

const MATERIAL = [1, 3, 3.25, 5, 9, 0]
const PROMOTION_GAIN = [0, 2, 2.25, 4, 8]
/**
 * The 16 public context features the model derives from the encoded board and an
 * action (`action_context` in model.py): mover type (6), target type (6), target
 * own/enemy occupancy (2), enemy material (1) and promotion gain (1). Card targets
 * stand in for absent move coordinates. Written into `inputs[offset..offset+16)`.
 */
export function actionContext(observation: Float32Array, inputs: Float32Array, offset: number) {
  // Action layout: kind 0-5, from 6-8, to 9-11, target 12-14, promotion 15-19.
  const pick = (base: number) => inputs[base + 2] > 0 ? base : 12
  const pieces = (base: number, out: number[]) => {
    const present = inputs[base + 2]
    const x = Math.min(7, Math.max(0, Math.round(inputs[base] * 7))), y = Math.min(7, Math.max(0, Math.round(inputs[base + 1] * 7)))
    const square = y * 8 + x
    for (let plane = 0; plane < 12; plane++) out[plane] = observation[plane * 64 + square] * present
  }
  const source: number[] = new Array(12), target: number[] = new Array(12)
  pieces(pick(6), source)
  pieces(pick(9), target)
  let own = 0, enemy = 0, enemyMaterial = 0, promotion = 0
  for (let t = 0; t < 6; t++) {
    inputs[offset + t] = source[t] + source[6 + t]
    inputs[offset + 6 + t] = target[t] + target[6 + t]
    own += target[t]; enemy += target[6 + t]; enemyMaterial += target[6 + t] * MATERIAL[t]
  }
  for (let p = 0; p < 5; p++) promotion += inputs[15 + p] * PROMOTION_GAIN[p]
  inputs[offset + 12] = own
  inputs[offset + 13] = enemy
  inputs[offset + 14] = enemyMaterial / 9
  inputs[offset + 15] = promotion / 9
}

/** Softmax over logits (stable), as float64 probabilities. */
export function softmax(logits: ArrayLike<number>): Float64Array {
  let max = -Infinity
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i])
  const out = new Float64Array(logits.length)
  let sum = 0
  for (let i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] - max); sum += out[i] }
  for (let i = 0; i < logits.length; i++) out[i] /= sum
  return out
}
