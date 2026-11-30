/** Seeded randomness for search, belief sampling and self-play (never the game's seed). */
export type Random = () => number

/** sfc32 seeded from a string through a 128-bit FNV-style mix; uniform in [0, 1). */
export function seededRandom(seed: string): Random {
  let h1 = 1779033703, h2 = 3144134277, h3 = 1013904242, h4 = 2773480762
  for (let i = 0; i < seed.length; i++) {
    const k = seed.charCodeAt(i)
    h1 = h2 ^ Math.imul(h1 ^ k, 597399067)
    h2 = h3 ^ Math.imul(h2 ^ k, 2869860233)
    h3 = h4 ^ Math.imul(h3 ^ k, 951274213)
    h4 = h1 ^ Math.imul(h4 ^ k, 2716044179)
  }
  let a = Math.imul(h3 ^ (h1 >>> 18), 597399067) >>> 0, b = Math.imul(h4 ^ (h2 >>> 22), 2869860233) >>> 0
  let c = Math.imul(h1 ^ (h3 >>> 17), 951274213) >>> 0, d = Math.imul(h2 ^ (h4 >>> 19), 2716044179) >>> 0
  const next = () => {
    a >>>= 0; b >>>= 0; c >>>= 0; d >>>= 0
    let t = (a + b) | 0
    a = b ^ (b >>> 9); b = (c + (c << 3)) | 0
    c = (c << 21) | (c >>> 11); d = (d + 1) | 0
    t = (t + d) | 0; c = (c + t) | 0
    return (t >>> 0) / 4294967296
  }
  for (let i = 0; i < 12; i++) next()
  return next
}

function normal(random: Random) {
  let u = 0
  while (u === 0) u = random()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random())
}

/** Gamma(shape, 1) by Marsaglia–Tsang, with the shape < 1 boost. */
export function gamma(shape: number, random: Random): number {
  if (!(shape > 0)) throw new RangeError('gamma shape must be positive.')
  if (shape < 1) {
    let u = 0
    while (u === 0) u = random()
    return gamma(shape + 1, random) * Math.pow(u, 1 / shape)
  }
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d)
  for (;;) {
    let x: number, v: number
    do { x = normal(random); v = 1 + c * x } while (v <= 0)
    v = v * v * v
    const u = random()
    if (u < 1 - 0.0331 * x * x * x * x || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v
  }
}

/** A sample from a symmetric Dirichlet(alpha) over `count` outcomes. */
export function dirichlet(alpha: number, count: number, random: Random): Float64Array {
  const out = new Float64Array(count)
  let sum = 0
  for (let i = 0; i < count; i++) { out[i] = gamma(alpha, random); sum += out[i] }
  if (sum <= 0) { out.fill(1 / count); return out }
  for (let i = 0; i < count; i++) out[i] /= sum
  return out
}

/** Index drawn from unnormalized non-negative weights. */
export function sampleIndex(weights: ArrayLike<number>, random: Random): number {
  let total = 0
  for (let i = 0; i < weights.length; i++) total += weights[i]
  let target = random() * total
  for (let i = 0; i < weights.length; i++) { target -= weights[i]; if (target < 0) return i }
  return weights.length - 1
}
