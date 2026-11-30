import test from 'node:test'
import assert from 'node:assert/strict'
import { searchObservation, bestIndex, DEFAULT_MCTS } from '../../src/ai/network/mcts/ismcts.ts'
import { seededRandom } from '../../src/ai/network/mcts/random.ts'
import { createSearchAgent } from '../../src/ai/alpha-beta/search.ts'
import { observe, solved, tacticalPositions } from '../../scripts/lib/tactics-suite.mjs'

// Search mechanics on the tactical suite, independent of any trained network: uniform
// priors and a material value (capped by tanh). Every position must be solved through
// engine transitions, terminal adjudication, chance nodes and card effects.
const MATERIAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 }
const material = { name: 'material', statistics: { evaluations: 0, cacheHits: 0, milliseconds: 0 }, evaluate(observation, options) {
  const balance = observation.board.reduce((sum, piece) => sum + MATERIAL[piece.type] * (piece.color === observation.viewer ? 1 : -1), 0)
  return { priors: new Float64Array(options.length).fill(1 / options.length), value: Math.tanh(balance / 6) }
} }

test('every tactical position is a valid scenario with its expected actions available', () => {
  for (const position of tacticalPositions()) {
    const observation = observe(position)
    const ids = new Set(observation.actionCandidates.map(option => option.id))
    for (const id of position.accept ?? position.forbid) assert.ok(ids.has(id), `${position.id}: ${id} is a visible proposal`)
    assert.equal(observation.result.terminal, false, position.id)
  }
})

test('ISMCTS with a material evaluator solves the chess and artifact tactics', () => {
  for (const position of tacticalPositions()) {
    const observation = observe(position)
    const result = searchObservation(observation, observation.actionCandidates, material, { ...DEFAULT_MCTS, simulations: 400, worlds: 4, belief: 'none', fpuReduction: 0 },
      { random: seededRandom(position.id), seed: position.id })
    const choice = result.options[bestIndex(result)].id
    assert.ok(solved(position, choice), `${position.id}: chose ${choice}`)
  }
})

test('the alpha-beta AI solves the suite too (a regression baseline)', () => {
  for (const position of tacticalPositions()) {
    const choice = createSearchAgent({ nodes: 800 }).choose(observe(position))
    assert.ok(solved(position, choice), `${position.id}: chose ${choice}`)
  }
})
