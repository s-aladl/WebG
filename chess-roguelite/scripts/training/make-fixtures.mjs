// Writes tests/fixtures/encoding-v1.json: private observations from seeded games with
// frequent card play, with the TypeScript feature-v1 encodings of each observation and
// its visible proposals. training/tests/test_encoding_parity.py checks them against the
// Python reference encoder (training/alphazero/reference_encoding.py).
//
//   node --experimental-strip-types scripts/training/make-fixtures.mjs
import { writeFileSync, mkdirSync } from 'node:fs'
import { actionCatalogue } from '../../src/game/actions.ts'
import { artifactRoll } from '../../src/game/artifacts.ts'
import { createGameState, dispatchGame, gameStatus } from '../../src/game/state.ts'
import { observeGameState } from '../../src/simulation/environment.ts'
import { compactAction, encodeAction, encodeObservation, expandAction, nonzeroIndices } from '../../src/ai/network/encoding.ts'
import { uniformEvaluator } from '../../src/ai/network/mcts/evaluator.ts'
import { DEFAULT_SELF_PLAY, playSelfPlayGame } from '../../src/ai/network/selfplay.ts'
import { writeShard } from '../lib/replay.mjs'

const cases = []
for (const seed of ['fixture:a', 'fixture:b', 'fixture:c']) {
  let state = createGameState(seed)
  for (let index = 0; index < 90 && !gameStatus(state).over; index++) {
    if (index % 4 === 0 || state.actionLog.length && index % 7 === 0) {
      // The reference encoder accepts only the acting player's observation (as search uses).
      for (const viewer of [state.chess.turn()]) {
        const observation = observeGameState(state, viewer)
        const dense = encodeObservation(observation)
        const indices = nonzeroIndices(dense)
        // encodeAction(option) === expandAction(compact) is asserted in tests/ai/network.test.mjs.
        const actions = observation.actionCandidates.map(option => {
          const compact = compactAction(option, viewer)
          if (encodeAction(option, viewer).some((value, index) => value !== expandAction(compact)[index])) throw new Error('compact mismatch')
          return { option, compact: Array.from(compact) }
        })
        const { actionCandidates: _, ...stored } = observation // listed once, in `actions`
        cases.push({ observation: stored, indices: Array.from(indices), values: Array.from(indices, i => dense[i]), actions })
      }
    }
    const entries = actionCatalogue(state)
    const plays = entries.filter(entry => entry.option.kind === 'play')
    const pool = plays.length && artifactRoll(`${seed}:mode:${index}`) < 0.7 ? plays : entries
    state = { ...dispatchGame(state, pool[Math.floor(artifactRoll(`${seed}:pick:${index}`) * pool.length)].action).state, previous: undefined }
  }
}
mkdirSync('tests/fixtures', { recursive: true })
writeFileSync('tests/fixtures/encoding-v1.json', `${JSON.stringify({ featureVersion: 1, cases })}\n`)
console.log(`tests/fixtures/encoding-v1.json: ${cases.length} observations, ${cases.reduce((sum, c) => sum + c.actions.length, 0)} actions`)

// A small replay shard from two short self-play games (uniform evaluator), read by
// training/tests/test_replay.py to check the Python reader against the real writer.
const settings = { ...DEFAULT_SELF_PLAY, search: { ...DEFAULT_SELF_PLAY.search, simulations: 16, worlds: 2, belief: 'hand' }, maxTurns: 10, maxActions: 80 }
const games = ['fixture:replay:0', 'fixture:replay:1'].map(seed => playSelfPlayGame({ seed, evaluator: uniformEvaluator(), settings }))
writeShard('tests/fixtures/replay-small.wcrb', games, { fixture: true })
writeFileSync('tests/fixtures/replay-small.json', `${JSON.stringify(games.map(game => ({ seed: game.seed, winner: game.result.winner,
  samples: game.samples.map(s => ({ player: s.player, phase: s.phase, turn: s.turn, value: s.value, indices: Array.from(s.indices), policy: Array.from(s.policy), actions: Array.from(s.actions) })) })))}\n`)
console.log(`tests/fixtures/replay-small.wcrb: ${games.reduce((sum, g) => sum + g.samples.length, 0)} samples`)
