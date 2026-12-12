import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { ACTION_SIZE, COMPACT_ACTION_BYTES, compactAction, encodeAction, encodeObservation, expandAction, nonzeroIndices, OBSERVATION_SIZE } from '../../src/ai/network/encoding.ts'
import { PolicyValueNetwork, parseNetworkFile, softmax } from '../../src/ai/network/inference.ts'
import { createGameState } from '../../src/game/state.ts'
import { observeGameState } from '../../src/simulation/environment.ts'

const fixture = name => new URL(`../fixtures/${name}`, import.meta.url)

test('the TypeScript forward pass equals PyTorch on the cross-language fixture network', () => {
  const network = new PolicyValueNetwork(readFileSync(fixture('network-tiny.wcnet')))
  const { cases } = JSON.parse(readFileSync(fixture('network-tiny.json'), 'utf8'))
  assert.equal(network.hidden, 8)
  for (const item of cases) {
    const observation = new Float32Array(OBSERVATION_SIZE)
    item.indices.forEach((index, k) => { observation[index] = item.values[k] })
    const count = item.compact.length / COMPACT_ACTION_BYTES
    const actions = new Float32Array(count * ACTION_SIZE)
    const compact = Uint8Array.from(item.compact)
    for (let a = 0; a < count; a++) expandAction(compact, a * COMPACT_ACTION_BYTES, actions, a * ACTION_SIZE)
    const { logits, value } = network.evaluate(observation, nonzeroIndices(observation), actions, count)
    assert.ok(Math.abs(value - item.value) < 1e-5, `value ${value} vs ${item.value}`)
    item.logits.forEach((expected, a) => assert.ok(Math.abs(logits[a] - expected) < 1e-4, `logit ${a}: ${logits[a]} vs ${expected}`))
  }
})

test('the action-activation cache is exact: cached and uncached networks agree bit for bit, also in search', async () => {
  const { networkEvaluator } = await import('../../src/ai/network/mcts/evaluator.ts')
  const { searchObservation, DEFAULT_MCTS } = await import('../../src/ai/network/mcts/ismcts.ts')
  const { seededRandom } = await import('../../src/ai/network/mcts/random.ts')
  const bytes = readFileSync(fixture('network-tiny.wcnet'))
  const cached = new PolicyValueNetwork(bytes), plain = new PolicyValueNetwork(bytes, { actionCacheSize: 0 })
  const observation = observeGameState(createGameState('neural:cache'), 'w')
  const run = network => searchObservation(observation, observation.actionCandidates, networkEvaluator(network, { cacheSize: 0 }), { ...DEFAULT_MCTS, simulations: 60, worlds: 2, belief: 'hand' }, { random: seededRandom('cache'), seed: 'cache' })
  const a = run(cached), b = run(plain)
  assert.deepEqual(Array.from(a.visits), Array.from(b.visits))
  assert.deepEqual(Array.from(a.q), Array.from(b.q))
  assert.ok(cached.statistics.actionCacheHits > 0, 'moves recur across tree nodes')
  assert.equal(plain.statistics.actionCacheHits, 0)
})

test('network files are validated: magic, schema and tensor sizes', () => {
  const bytes = readFileSync(fixture('network-tiny.wcnet'))
  const { header } = parseNetworkFile(bytes)
  assert.equal(header.format, 'wildcard-chess-net')
  const corrupt = Uint8Array.from(bytes); corrupt[0] = 0
  assert.throws(() => new PolicyValueNetwork(corrupt), /Not a wildcard-chess network/)
  const text = new TextDecoder().decode(bytes.subarray(8, 8 + new DataView(bytes.buffer, bytes.byteOffset).getUint32(4, true)))
  assert.match(text, /"featureVersion":1/)
})

test('observation encoding is private: hidden enemy cards and effects never change features', () => {
  const state = createGameState('neural:privacy')
  const altered = { ...state, seed: 'other-seed', hands: { ...state.hands, b: state.hands.b.slice(0, 1) }, artifacts: { tiles: { e5: { ...state.hands.b[0], attachedAt: 0, definition: { ...state.hands.b[0].definition, id: 'mine', type: 'Square' } } }, pieces: {} } }
  const base = encodeObservation(observeGameState(state, 'w'))
  const other = encodeObservation(observeGameState(altered, 'w'))
  // Only the opponent hand count (a public counter) may differ.
  const differing = [...base.keys()].filter(index => base[index] !== other[index])
  assert.deepEqual(differing, [OBSERVATION_SIZE - 22 + 11])
})

test('compact action records expand to exactly the 39 action features', () => {
  const observation = observeGameState(createGameState('neural:actions'), 'w')
  for (const option of observation.actionCandidates) {
    const record = compactAction(option, 'w')
    assert.deepEqual(Array.from(expandAction(record)), Array.from(encodeAction(option, 'w')))
  }
  assert.throws(() => compactAction({ id: 'x', kind: 'fly' }, 'w'), /Unknown action kind/)
})

for (const name of ['network-v1', 'network-v2', 'network-v3']) {
  test(`${name} in models/ loads with the expected schema and its ISMCTS agent plays a legal action`, async () => {
    const { createAgent } = await import('../../src/ai/match.ts')
    const { parsePrior } = await import('../../src/ai/network/mcts/beliefPrior.ts')
    const { HeadlessGame } = await import('../../src/simulation/environment.ts')
    const network = new PolicyValueNetwork(readFileSync(new URL(`../../models/${name}.wcnet`, import.meta.url)))
    assert.equal(network.parameters, 467714)
    assert.equal(network.header.featureVersion, 1)
    const prior = parsePrior(JSON.parse(readFileSync(new URL('../../models/belief-prior.json', import.meta.url), 'utf8')))
    const agent = createAgent('mcts:sims=32,worlds=4', 'kept-model', undefined, { network, prior })
    const game = new HeadlessGame({ seed: 'network:kept-model' })
    const observation = game.observe('w')
    assert.equal(game.step(agent.choose(observation, observation.actionCandidates), 'w').accepted, true)
  })
}

test('softmax is stable and normalized', () => {
  const p = softmax([1000, 1000, -1e9])
  assert.ok(Math.abs(p[0] - 0.5) < 1e-12 && p[2] === 0)
})
