import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { artifactRoll } from '../../src/game/artifacts.ts'
import { uniformEvaluator } from '../../src/ai/network/mcts/evaluator.ts'
import { DEFAULT_SELF_PLAY, playSelfPlayGame } from '../../src/ai/network/selfplay.ts'
import { bradleyTerry, eloFromScore, pairedScore, pairScores, scoreFromElo, sprt, summarizePairs } from '../../scripts/lib/elo.mjs'
import { readShard, writeShard } from '../../scripts/lib/replay.mjs'

const settings = { ...DEFAULT_SELF_PLAY, search: { ...DEFAULT_SELF_PLAY.search, simulations: 12, worlds: 2, belief: 'hand' }, maxTurns: 8, maxActions: 60 }

test('replay shards round-trip every sample field exactly', () => {
  const games = ['replay:a', 'replay:b'].map(seed => playSelfPlayGame({ seed, evaluator: uniformEvaluator(), settings }))
  const directory = mkdtempSync(join(tmpdir(), 'replay-'))
  try {
    const path = join(directory, 'shard-0000.wcrb')
    writeShard(path, games, { test: true })
    const { header, arrays } = readShard(path)
    const samples = games.flatMap(game => game.samples)
    assert.equal(header.samples, samples.length)
    assert.equal(header.games.length, 2)
    assert.equal(header.games[0].samples, games[0].samples.length)
    samples.forEach((sample, i) => {
      assert.equal(arrays.player[i], sample.player === 'w' ? 0 : 1)
      assert.equal(arrays.value[i], sample.value)
      assert.deepEqual(Array.from(arrays.obsIndex.subarray(arrays.obsOffset[i], arrays.obsOffset[i + 1])), Array.from(sample.indices))
      assert.deepEqual(Array.from(arrays.policy.subarray(arrays.actOffset[i], arrays.actOffset[i + 1])), Array.from(sample.policy))
      assert.deepEqual(Array.from(arrays.actData.subarray(arrays.actOffset[i] * 7, arrays.actOffset[i + 1] * 7)), Array.from(sample.actions))
    })
  } finally { rmSync(directory, { recursive: true, force: true }) }
})

test('tournaments are fair: each pair is one seed played once with each colour, and offsets give fresh seeds', async () => {
  const { arena } = await import('../../scripts/lib/pool.mjs')
  const report = await arena({ focal: 'random', opponent: 'heuristic', pairs: 3, pairOffset: 5, seed: 'fair', workers: 2, maxTurns: 4, maxActions: 40, label: 'fairness' })
  assert.equal(report.records.length, 6)
  const byPair = new Map()
  for (const record of report.records) byPair.set(record.pair, [...(byPair.get(record.pair) ?? []), record.focalColour])
  assert.deepEqual([...byPair.keys()].sort(), [5, 6, 7], 'pairs continue from the offset')
  for (const colours of byPair.values()) assert.deepEqual(colours.sort(), ['b', 'w'], 'colours balanced within every pair')
  // The same pair index always means the same seed (deal and rolls), whichever run plays it.
  const again = await arena({ focal: 'random', opponent: 'heuristic', pairs: 1, pairOffset: 6, seed: 'fair', workers: 1, maxTurns: 4, maxActions: 40, label: 'fairness' })
  assert.deepEqual(again.records.map(r => [r.focalColour, r.turns, r.reason]), report.records.filter(r => r.pair === 6).map(r => [r.focalColour, r.turns, r.reason]))
})

test('worker pools return identical, ordered results regardless of worker count', async () => {
  const { runTasks } = await import('../../scripts/lib/pool.mjs')
  const tasks = [0, 1, 2, 3].flatMap(pair => ['w', 'b'].map(focalColour => ({ type: 'match', pair, focalColour, seed: `ai:pool:${pair}`,
    focal: 'search:nodes=40', opponent: 'heuristic', maxTurns: 8, maxActions: 80 })))
  tasks.push({ type: 'belief', seed: 'ai:pool:belief', agent: 'heuristic', maxTurns: 8, maxActions: 80 })
  const strip = results => results.map(({ latency, search, ...rest }) => rest)
  const single = strip(await runTasks(tasks, 1)), parallel = strip(await runTasks(tasks, 3))
  assert.deepEqual(parallel, single)
  assert.deepEqual(single.slice(0, 8).map(result => [result.pair, result.focalColour]), tasks.slice(0, 8).map(task => [task.pair, task.focalColour]))
})

test('teacher games record one-hot targets on the teacher\'s choices and outcome labels, after a random opening', async () => {
  const { playTeacherGame } = await import('../../src/ai/network/selfplay.ts')
  const { createHeuristicAgent } = await import('../../src/simulation/agents.ts')
  const chosen = []
  const teacher = seat => { const agent = createHeuristicAgent(`teacher:${seat}`); return { choose: (o, p) => { const id = agent.choose(o, p); chosen.push(id); return id } } }
  const game = playTeacherGame({ seed: 'teacher:test', teacher: { w: teacher('w'), b: teacher('b') }, randomTurns: 2, maxTurns: 10, maxActions: 100 })
  assert.ok(game.samples.length > 0 && game.samples.length <= chosen.length)
  for (const sample of game.samples) {
    assert.ok(sample.turn >= 2, 'no samples from the random opening')
    assert.deepEqual([...sample.policy].sort((a, b) => b - a).slice(0, 2), [1, 0], 'one-hot target')
    assert.equal(sample.value, game.result.winner ? (game.result.winner === sample.player ? 1 : -1) : 0)
  }
})

test('Elo conversions are inverse and paired scores give sensible intervals', () => {
  for (const elo of [-300, -35, 0, 35, 300]) assert.ok(Math.abs(eloFromScore(scoreFromElo(elo)) - elo) < 1e-6)
  assert.ok(Math.abs(scoreFromElo(35) - 0.55) < 0.001, '+35 Elo is about a 55% score')
  const records = [{ pair: 0, score: 1 }, { pair: 0, score: 0.5 }, { pair: 1, score: 0 }, { pair: 1, score: null }]
  assert.deepEqual(pairScores(records), [0.75, 0.25])
  const summary = pairedScore([1, 0.5, 0.75, 0.5, 1, 0.25], 'test')
  assert.ok(summary.ci95[0] <= summary.score && summary.score <= summary.ci95[1])
  assert.deepEqual(pairedScore([1, 0.5, 0.75], 'same'), pairedScore([1, 0.5, 0.75], 'same'))
})

test('paired summaries separate truncations and give a deterministic interval', () => {
  const records = [
    { pair: 0, focalColour: 'w', score: 1, reason: 'checkmate', turns: 30 }, { pair: 0, focalColour: 'b', score: 0.5, reason: 'stalemate', turns: 40 },
    { pair: 1, focalColour: 'w', score: null, reason: 'max-turns', turns: 120 }, { pair: 1, focalColour: 'b', score: 0, reason: 'checkmate', turns: 20 },
  ]
  const summary = summarizePairs(records, 'summary')
  assert.deepEqual([summary.wins, summary.draws, summary.losses, summary.truncations], [1, 1, 1, 1])
  assert.equal(summary.scoreNatural, 0.5)
  assert.equal(summary.scoreTruncationsHalf, 0.5)
  assert.ok(summary.ci95TruncationsHalf[0] <= summary.scoreTruncationsHalf && summary.scoreTruncationsHalf <= summary.ci95TruncationsHalf[1])
  assert.deepEqual(summarizePairs(records, 'summary'), summary)
})

test('the GSPRT accepts a clearly stronger candidate, rejects an equal one, and waits when unsure', () => {
  const draw = (score, n, key) => Array.from({ length: n }, (_, i) => {
    const games = [0, 1].map(g => { const r = artifactRoll(`${key}:${i}:${g}`); return r < score * 0.8 ? 1 : r < score * 0.8 + 0.2 ? 0.5 : 0 })
    return (games[0] + games[1]) / 2
  })
  assert.equal(sprt(draw(0.7, 200, 'strong')).decision, 'H1')
  assert.equal(sprt(draw(0.42, 300, 'equal')).decision, 'H0')
  assert.equal(sprt(draw(0.55, 10, 'few')).decision, null)
})

test('Bradley-Terry recovers known ratings from simulated games, anchored at zero', () => {
  const truth = { anchor: 0, strong: 200, weak: -150 }
  const players = Object.keys(truth), games = []
  for (let i = 0; i < 6000; i++) {
    const a = players[i % 3], b = players[(i + 1 + (i % 2)) % 3]
    if (a === b) continue
    games.push({ a, b, score: artifactRoll(`bt:${i}`) < scoreFromElo(truth[a] - truth[b]) ? 1 : 0 })
  }
  const ratings = Object.fromEntries(bradleyTerry(games, 'anchor').map(entry => [entry.player, entry]))
  assert.equal(ratings.anchor.elo, 0)
  for (const player of ['strong', 'weak']) {
    assert.ok(Math.abs(ratings[player].elo - truth[player]) < 3 * ratings[player].se + 10, `${player}: ${ratings[player].elo} ± ${ratings[player].se}`)
    assert.ok(ratings[player].se > 0 && ratings[player].se < 30)
  }
})
