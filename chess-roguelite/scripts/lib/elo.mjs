// Match statistics: Elo from scores, paired-seed confidence intervals, a generalized
// sequential probability ratio test (GSPRT) for promotion, and a Bradley–Terry rating
// list with standard errors. Pair scores are the mean of a seed's two games (colours
// swapped), so they already cancel deal and colour luck (pentanomial outcomes).
import { artifactRoll } from '../../src/game/artifacts.ts'

export const scoreFromElo = elo => 1 / (1 + 10 ** (-elo / 400))
export function eloFromScore(score) {
  const s = Math.min(1 - 1e-4, Math.max(1e-4, score))
  return -400 * Math.log10(1 / s - 1)
}

const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length

/** Score, its standard error over pairs, a seeded bootstrap 95% interval, and the Elo equivalents. */
export function pairedScore(pairScores, seed = 'bootstrap') {
  const n = pairScores.length
  if (!n) return null
  const m = mean(pairScores)
  const variance = n > 1 ? pairScores.reduce((sum, x) => sum + (x - m) ** 2, 0) / (n - 1) : 0
  const samples = []
  for (let draw = 0; draw < 2000; draw++) {
    let total = 0
    for (let i = 0; i < n; i++) total += pairScores[Math.floor(artifactRoll(`${seed}:${draw}:${i}`) * n)]
    samples.push(total / n)
  }
  samples.sort((a, b) => a - b)
  const ci = [samples[Math.floor(0.025 * samples.length)], samples[Math.floor(0.975 * samples.length)]]
  return { pairs: n, score: m, se: Math.sqrt(variance / n), ci95: ci, elo: eloFromScore(m), eloCi95: ci.map(eloFromScore) }
}

/**
 * GSPRT of H0: Elo = elo0 against H1: Elo = elo1 on pair scores (normal approximation
 * with the observed pair variance). Returns the log-likelihood ratio and the decision.
 */
export function sprt(pairScores, { elo0 = 0, elo1 = 35, alpha = 0.05, beta = 0.05 } = {}) {
  const n = pairScores.length
  const lower = Math.log(beta / (1 - alpha)), upper = Math.log((1 - beta) / alpha)
  if (n < 2) return { llr: 0, lower, upper, decision: null }
  const m = mean(pairScores)
  const variance = Math.max(1e-3, pairScores.reduce((sum, x) => sum + (x - m) ** 2, 0) / (n - 1))
  const s0 = scoreFromElo(elo0), s1 = scoreFromElo(elo1)
  const llr = n * ((m - s0) ** 2 - (m - s1) ** 2) / (2 * variance)
  return { llr, lower, upper, decision: llr >= upper ? 'H1' : llr <= lower ? 'H0' : null }
}

/**
 * Bradley–Terry ratings (Elo scale) from game results { a, b, score } (score for a:
 * 1, 0.5 or 0), anchored so `anchor` is 0. Draws count as half a win each (the
 * standard logistic model). Standard errors come from the inverse Fisher information.
 */
export function bradleyTerry(games, anchor) {
  const players = [...new Set(games.flatMap(game => [game.a, game.b]))].sort()
  if (!players.includes(anchor)) throw new Error(`Anchor ${anchor} has no games.`)
  const index = new Map(players.map((player, i) => [player, i]))
  const wins = players.map(() => 0), pairs = new Map()
  for (const { a, b, score } of games) {
    wins[index.get(a)] += score; wins[index.get(b)] += 1 - score
    const key = index.get(a) < index.get(b) ? `${index.get(a)},${index.get(b)}` : `${index.get(b)},${index.get(a)}`
    pairs.set(key, (pairs.get(key) ?? 0) + 1)
  }
  // Minorize–maximize iterations on strengths; a tiny prior game against the anchor keeps
  // undefeated or winless players finite.
  let strength = players.map(() => 1)
  const prior = 0.5
  for (let iteration = 0; iteration < 2000; iteration++) {
    const next = strength.map((s, i) => {
      let denominator = 0
      for (const [key, count] of pairs) {
        const [x, y] = key.split(',').map(Number)
        if (x === i) denominator += count / (s + strength[y])
        else if (y === i) denominator += count / (s + strength[x])
      }
      const a = index.get(anchor)
      if (i !== a) denominator += 2 * prior / (s + strength[a])
      return (wins[i] + (i !== a ? prior : 0)) / Math.max(1e-12, denominator)
    })
    const scale = next[index.get(anchor)]
    let change = 0
    for (let i = 0; i < next.length; i++) { next[i] /= scale; change = Math.max(change, Math.abs(Math.log(next[i] / strength[i]))) }
    strength = next
    if (change < 1e-9) break
  }
  const rating = strength.map(s => 400 * Math.log10(s))
  // Fisher information in natural-log strengths; drop the anchor row/column and invert.
  const free = players.map((_, i) => i).filter(i => i !== index.get(anchor))
  const size = free.length
  const info = Array.from({ length: size }, () => new Float64Array(size))
  const position = new Map(free.map((p, k) => [p, k]))
  for (const [key, count] of pairs) {
    const [x, y] = key.split(',').map(Number)
    const p = strength[x] / (strength[x] + strength[y]), w = count * p * (1 - p)
    for (const [u, v] of [[x, y], [y, x]]) if (position.has(u)) {
      info[position.get(u)][position.get(u)] += w
      if (position.has(v)) info[position.get(u)][position.get(v)] -= w
    }
  }
  const inverse = invert(info)
  const scale = 400 / Math.LN10
  return players.map((player, i) => ({ player, elo: rating[i], se: i === index.get(anchor) ? 0 : inverse ? Math.sqrt(Math.max(0, inverse[position.get(i)][position.get(i)])) * scale : null,
    games: games.filter(game => game.a === player || game.b === player).length }))
    .sort((x, y) => y.elo - x.elo)
}

function invert(matrix) {
  const n = matrix.length
  const a = matrix.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))])
  for (let col = 0; col < n; col++) {
    let pivot = col
    for (let row = col + 1; row < n; row++) if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row
    if (Math.abs(a[pivot][col]) < 1e-12) return null
    ;[a[col], a[pivot]] = [a[pivot], a[col]]
    const p = a[col][col]
    for (let j = 0; j < 2 * n; j++) a[col][j] /= p
    for (let row = 0; row < n; row++) if (row !== col) {
      const factor = a[row][col]
      if (factor) for (let j = 0; j < 2 * n; j++) a[row][j] -= factor * a[col][j]
    }
  }
  return a.map(row => row.slice(n))
}

/**
 * Paired-colour summary of arena records ({ pair, score: 1 | 0.5 | 0 | null, turns }),
 * with a seeded bootstrap 95% interval over seed pairs. Truncations (score null) count
 * 0.5 only in the explicitly labelled `scoreTruncationsHalf`.
 */
export function summarizePairs(games, seed = 'bootstrap') {
  const count = predicate => games.filter(predicate).length
  const natural = games.filter(game => game.score !== null)
  const pairs = new Map()
  for (const game of games) pairs.set(game.pair, [...(pairs.get(game.pair) ?? []), game.score ?? 0.5])
  const pairMeans = [...pairs.values()].map(scores => scores.reduce((sum, score) => sum + score, 0) / scores.length)
  const average = values => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : NaN
  const samples = []
  for (let draw = 0; draw < 2000 && pairMeans.length; draw++) {
    samples.push(average(pairMeans.map((_, index) => pairMeans[Math.floor(artifactRoll(`${seed}:${draw}:${index}`) * pairMeans.length)])))
  }
  samples.sort((a, b) => a - b)
  return {
    games: games.length, pairs: pairs.size,
    wins: count(game => game.score === 1), draws: count(game => game.score === 0.5), losses: count(game => game.score === 0),
    truncations: count(game => game.score === null),
    scoreNatural: natural.length ? average(natural.map(game => game.score)) : null,
    scoreTruncationsHalf: average(games.map(game => game.score ?? 0.5)),
    ci95TruncationsHalf: samples.length ? [samples[Math.floor(0.025 * samples.length)], samples[Math.floor(0.975 * samples.length)]] : null,
    averageTurns: average(games.map(game => game.turns)),
  }
}

/** Pair scores (mean of each seed's two games) from arena records; truncations count 0.5. */
export function pairScores(records) {
  const pairs = new Map()
  for (const record of records) pairs.set(record.pair, [...(pairs.get(record.pair) ?? []), record.score ?? 0.5])
  return [...pairs.values()].map(scores => mean(scores))
}
