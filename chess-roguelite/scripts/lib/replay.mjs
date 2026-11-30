// Replay shards: columnar binary files of self-play decisions, read by
// training/alphazero/replay.py. Layout: 'WCRB', uint32 header length, JSON header,
// zero padding to 8 bytes, then little-endian arrays (each 8-byte aligned) listed in
// header.arrays as { dtype, offset, length } relative to the data start.
//
// Per sample: game index, player (0 white, 1 black), phase (0 artifact, 1 move),
// completed turns, outcome value for that player, root search value, sparse
// observation (uint16 indices, float32 values) and its proposals as 7-byte compact
// actions with the float32 visit distribution.
import { readFileSync, renameSync, writeFileSync, mkdirSync } from 'node:fs'
import { dirname } from 'node:path'

const MAGIC = 0x42524357 // 'WCRB'
const TYPES = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, float32: Float32Array }

export function packShard(games, meta = {}) {
  const samples = games.flatMap((game, index) => game.samples.map(sample => ({ ...sample, game: index })))
  const S = samples.length
  const nonzeros = samples.reduce((sum, s) => sum + s.indices.length, 0)
  const actions = samples.reduce((sum, s) => sum + s.policy.length, 0)
  const arrays = {
    game: new Uint32Array(S), player: new Uint8Array(S), phase: new Uint8Array(S), turn: new Uint16Array(S),
    value: new Float32Array(S), rootValue: new Float32Array(S),
    obsOffset: new Uint32Array(S + 1), obsIndex: new Uint16Array(nonzeros), obsValue: new Float32Array(nonzeros),
    actOffset: new Uint32Array(S + 1), actData: new Uint8Array(actions * 7), policy: new Float32Array(actions),
  }
  let nz = 0, ac = 0
  samples.forEach((s, i) => {
    arrays.game[i] = s.game; arrays.player[i] = s.player === 'w' ? 0 : 1; arrays.phase[i] = s.phase === 'artifact' ? 0 : 1
    arrays.turn[i] = Math.min(65535, s.turn); arrays.value[i] = s.value; arrays.rootValue[i] = s.rootValue
    arrays.obsOffset[i] = nz; arrays.obsIndex.set(s.indices, nz); arrays.obsValue.set(s.values, nz); nz += s.indices.length
    arrays.actOffset[i] = ac; arrays.actData.set(s.actions, ac * 7); arrays.policy.set(s.policy, ac); ac += s.policy.length
  })
  arrays.obsOffset[S] = nz; arrays.actOffset[S] = ac
  const layout = {}
  let offset = 0
  const chunks = []
  for (const [name, array] of Object.entries(arrays)) {
    const dtype = Object.keys(TYPES).find(key => array instanceof TYPES[key])
    layout[name] = { dtype, offset, length: array.length }
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength)
    const padded = Math.ceil(bytes.length / 8) * 8
    const chunk = new Uint8Array(padded); chunk.set(bytes)
    chunks.push(chunk); offset += padded
  }
  const header = new TextEncoder().encode(JSON.stringify({
    format: 'wildcard-replay', version: 1, featureVersion: 1, compactActionBytes: 7, samples: S, nonzeros, actions,
    games: games.map(({ samples: gameSamples, ...rest }) => ({ ...rest, samples: gameSamples.length })), arrays: layout, meta,
  }))
  const start = Math.ceil((8 + header.length) / 8) * 8
  const out = new Uint8Array(start + offset)
  new DataView(out.buffer).setUint32(0, MAGIC, true)
  new DataView(out.buffer).setUint32(4, header.length, true)
  out.set(header, 8)
  let position = start
  for (const chunk of chunks) { out.set(chunk, position); position += chunk.length }
  return out
}

/** Write atomically (temporary file + rename), so a crash never leaves a partial shard. */
export function writeShard(path, games, meta) {
  mkdirSync(dirname(path), { recursive: true })
  const temporary = `${path}.tmp`
  writeFileSync(temporary, packShard(games, meta))
  renameSync(temporary, path)
}

export function readShard(path) {
  const bytes = readFileSync(path)
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (view.getUint32(0, true) !== MAGIC) throw new Error(`${path} is not a replay shard.`)
  const length = view.getUint32(4, true)
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length)))
  const start = Math.ceil((8 + length) / 8) * 8
  const arrays = {}
  for (const [name, { dtype, offset, length: count }] of Object.entries(header.arrays)) {
    const Type = TYPES[dtype]
    const begin = bytes.byteOffset + start + offset
    arrays[name] = new Type(bytes.buffer.slice(begin, begin + count * Type.BYTES_PER_ELEMENT))
  }
  return { header, arrays }
}
