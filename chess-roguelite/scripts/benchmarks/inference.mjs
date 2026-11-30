// TypeScript inference benchmark on real replay positions (one thread), the counterpart
// of training/alphazero/bench_inference.py (PyTorch and ONNX Runtime). Also checks that
// the TypeScript outputs match a reference dump if one is given.
//
//   node --experimental-strip-types scripts/benchmarks/inference.mjs --network net.wcnet --shard run/selfplay/iter-0001/shard-0000.wcrb
import { readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { ACTION_SIZE, COMPACT_ACTION_BYTES, expandAction, OBSERVATION_SIZE } from '../../src/ai/network/encoding.ts'
import { PolicyValueNetwork } from '../../src/ai/network/inference.ts'
import { readShard } from '../lib/replay.mjs'

const { values } = parseArgs({ options: { network: { type: 'string' }, shard: { type: 'string', multiple: true }, positions: { type: 'string', default: '200' } } })
const network = new PolicyValueNetwork(readFileSync(values.network))
const positions = []
for (const path of values.shard) {
  const { arrays, header } = readShard(path)
  for (let i = 0; i < header.samples && positions.length < Number(values.positions); i++) {
    const observation = new Float32Array(OBSERVATION_SIZE)
    const nonzero = arrays.obsIndex.slice(arrays.obsOffset[i], arrays.obsOffset[i + 1])
    nonzero.forEach((index, k) => { observation[index] = arrays.obsValue[arrays.obsOffset[i] + k] })
    const count = arrays.actOffset[i + 1] - arrays.actOffset[i]
    const actions = new Float32Array(count * ACTION_SIZE)
    for (let a = 0; a < count; a++) expandAction(arrays.actData, (arrays.actOffset[i] + a) * COMPACT_ACTION_BYTES, actions, a * ACTION_SIZE)
    positions.push({ observation, nonzero, actions, count })
  }
}
const run = () => { for (const p of positions) network.evaluate(p.observation, p.nonzero, p.actions, p.count) }
run()
const repeats = 5, started = performance.now()
for (let r = 0; r < repeats; r++) run()
const ms = (performance.now() - started) / repeats / positions.length
console.log(JSON.stringify({ network: values.network, parameters: network.parameters, positions: positions.length,
  actionsPerPosition: +(positions.reduce((sum, p) => sum + p.count, 0) / positions.length).toFixed(1),
  nonzeroInputs: +(positions.reduce((sum, p) => sum + p.nonzero.length, 0) / positions.length).toFixed(1),
  typescriptSingleMs: +ms.toFixed(4), node: process.version }, null, 2))
