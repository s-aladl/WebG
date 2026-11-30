import type { Color } from 'chess.js'
import type { ActionOption, Observation } from '../../simulation/protocol.ts'

/**
 * Feature encoding version 1: the observation and action vectors the original PPO
 * network (467,714 parameters) was trained on, ported exactly from its Python
 * `encoding.py` (parity is tested against that reference). Only allowlisted
 * private-observation fields are read; seeds, card instance IDs, opponent cards and
 * histories never reach the network. Black's ranks are flipped so either player's
 * home rank is at the bottom; files keep their names.
 */
export const FEATURE_VERSION = 1
export const ARTIFACT_IDS = [
  'mine', 'wall', 'freeze', 'phoenix-mark', 'kamikaze', 'reverse',
  'stasis', 'gamble', 'bomb', 'mimic', 'hunger', 'rescue-flag',
  'clear', 'castle-seal', 'phase',
] as const
const PIECE_TYPES = ['p', 'n', 'b', 'r', 'q', 'k'] as const
export const ACTION_KINDS = ['move', 'play', 'activate', 'skip', 'lock', 'resign'] as const
const PROMOTIONS = [undefined, 'n', 'b', 'r', 'q'] as const
export const BOARD_PLANES = 51
export const HAND_FEATURES = 3 * 17
export const GLOBAL_FEATURES = 22
export const OBSERVATION_SIZE = BOARD_PLANES * 64 + HAND_FEATURES + GLOBAL_FEATURES // 3,337
export const ACTION_SIZE = ACTION_KINDS.length + 3 * 3 + PROMOTIONS.length + 4 + ARTIFACT_IDS.length // 39
/** Bytes per compact action record in replay files (see `compactAction`). */
export const COMPACT_ACTION_BYTES = 7
const NONE = 255

/** The observation fields the encoder reads (action candidates are not features). */
export type EncodableObservation = Pick<Observation, 'viewer' | 'toPlay' | 'phase' | 'fen' | 'board' | 'hand' | 'opponentHandCount' | 'artifacts'
  | 'frozen' | 'stasis' | 'mimics' | 'origins' | 'currentRound' | 'completedTurns' | 'movesRemaining' | 'check'> & { result: { terminated: boolean } }

const artifactIndex = new Map<string, number>(ARTIFACT_IDS.map((id, index) => [id, index]))
function artifact(id: string) {
  const index = artifactIndex.get(id)
  if (index === undefined) throw new RangeError(`Unknown artifact ${id}; update the feature version before extending the pool.`)
  return index
}
/** Viewer-relative square index rank * 8 + file, or 255 for no square. */
export function relativeSquare(square: string | undefined, viewer: Color): number {
  if (square === undefined) return NONE
  const file = square.charCodeAt(0) - 97, rank = square.charCodeAt(1) - 49
  if (square.length !== 2 || file < 0 || file > 7 || rank < 0 || rank > 7) throw new RangeError(`Invalid square: ${square}`)
  return (viewer === 'w' ? rank : 7 - rank) * 8 + file
}
const bounded = (value: number, scale: number) => {
  if (!Number.isFinite(value)) throw new RangeError('Feature counters must be finite.')
  return Math.min(Math.max(value, 0), scale) / scale
}
function writeCoordinates(out: Float32Array, offset: number, index: number) {
  if (index === NONE) { out[offset] = 0; out[offset + 1] = 0; out[offset + 2] = 0; return }
  out[offset] = (index & 7) / 7; out[offset + 1] = (index >> 3) / 7; out[offset + 2] = 1
}

/**
 * Dense float32 observation vector (length 3,337). Planes: 12 own/enemy piece
 * types; 15 own tile types; 15 own attachment types; armed flags; Freeze/Stasis
 * duration; three Mimic partner-coordinate planes; three previous-square planes.
 * Then three own hand slots and public counters.
 */
export function encodeObservation(observation: EncodableObservation, out = new Float32Array(OBSERVATION_SIZE)): Float32Array {
  const viewer = observation.viewer
  if (viewer !== 'w' && viewer !== 'b') throw new RangeError('viewer must be w or b.')
  out.fill(0)
  const plane = (index: number, square: number) => index * 64 + square
  const own = new Set<string>()
  for (const piece of observation.board) {
    const type = PIECE_TYPES.indexOf(piece.type)
    if (type < 0 || (piece.color !== 'w' && piece.color !== 'b')) throw new RangeError('Unknown board piece.')
    out[plane((piece.color === viewer ? 0 : 6) + type, relativeSquare(piece.square, viewer))] = 1
    if (piece.color === viewer) own.add(piece.square)
  }
  for (const [category, offset] of [['tiles', 12], ['pieces', 27]] as const) {
    for (const item of observation.artifacts[category]) {
      if (item.owner !== viewer) continue
      const square = relativeSquare(item.square, viewer)
      out[plane(offset + artifact(item.artifactId), square)] = 1
      if (item.armed) out[plane(42, square)] = 1
    }
  }
  for (const effect of observation.frozen) if (effect.owner === viewer) out[plane(43, relativeSquare(effect.square, viewer))] = bounded(effect.untilRound - observation.currentRound + 1, 6)
  for (const effect of observation.stasis) if (effect.owner === viewer) out[plane(44, relativeSquare(effect.square, viewer))] = bounded(effect.remainingMoves, 6)
  const coordinates = new Float32Array(3)
  for (const link of observation.mimics) {
    if (link.owner !== viewer) continue
    for (const [source, partner] of [[link.a, link.b], [link.b, link.a]]) {
      writeCoordinates(coordinates, 0, relativeSquare(partner, viewer))
      const square = relativeSquare(source, viewer)
      for (let k = 0; k < 3; k++) out[plane(45 + k, square)] = coordinates[k]
    }
  }
  for (const origin of observation.origins) {
    if (!own.has(origin.square)) continue
    writeCoordinates(coordinates, 0, relativeSquare(origin.from, viewer))
    const square = relativeSquare(origin.square, viewer)
    for (let k = 0; k < 3; k++) out[plane(48 + k, square)] = coordinates[k]
  }
  const hand = BOARD_PLANES * 64
  const slots = new Set<number>()
  for (const card of observation.hand) {
    if (!Number.isInteger(card.slot) || card.slot < 0 || card.slot > 2 || slots.has(card.slot)) throw new RangeError('Own hand must use distinct slots 0, 1 and 2.')
    slots.add(card.slot)
    out[hand + card.slot * 17 + artifact(card.artifactId)] = 1
    out[hand + card.slot * 17 + 15] = 1
    out[hand + card.slot * 17 + 16] = card.locked ? 1 : 0
  }
  const fields = observation.fen.split(' ')
  if (fields.length !== 6) throw new RangeError('Expected six public FEN fields.')
  const enemy = viewer === 'w' ? 'b' : 'w'
  const rights = fields[2]
  const castling = viewer === 'w' ? ['K', 'Q', 'k', 'q'] : ['k', 'q', 'K', 'Q']
  const remaining = observation.movesRemaining ?? { w: 0, b: 0 }
  writeCoordinates(coordinates, 0, fields[3] === '-' ? NONE : relativeSquare(fields[3], viewer))
  const globals = [
    observation.phase === 'artifact' ? 1 : 0, observation.phase === 'move' ? 1 : 0,
    viewer === 'w' ? 1 : 0, viewer === 'b' ? 1 : 0,
    observation.toPlay === viewer ? 1 : 0, observation.toPlay === enemy ? 1 : 0,
    bounded(observation.currentRound, 100), bounded(observation.completedTurns, 600),
    bounded(remaining[viewer] ?? 0, 3), bounded(remaining[enemy] ?? 0, 3),
    observation.check ? 1 : 0, bounded(observation.opponentHandCount, 3),
    ...castling.map(right => rights.includes(right) ? 1 : 0),
    coordinates[0], coordinates[1], coordinates[2],
    bounded(Number(fields[4]), 100), bounded(Number(fields[5]), 300),
    observation.result.terminated ? 1 : 0,
  ]
  out.set(globals, hand + HAND_FEATURES)
  return out
}

/** Indices of the non-zero entries of a dense vector, ascending. */
export function nonzeroIndices(vector: Float32Array): Uint16Array {
  let count = 0
  for (let index = 0; index < vector.length; index++) if (vector[index] !== 0) count++
  const indices = new Uint16Array(count)
  for (let index = 0, next = 0; index < vector.length; index++) if (vector[index] !== 0) indices[next++] = index
  return indices
}

/**
 * Compact action record (7 bytes): kind, from, to and target as viewer-relative
 * squares (255 = none), promotion index, card slot + 1 (0 = none) and artifact
 * index + 1 (0 = none). Replay files store this; `expandAction` restores the
 * 39-feature vector exactly. Opaque action IDs are never features.
 */
export function compactAction(option: ActionOption, viewer: Color, out = new Uint8Array(COMPACT_ACTION_BYTES), offset = 0): Uint8Array {
  const kind = ACTION_KINDS.indexOf(option.kind)
  if (kind < 0) throw new RangeError('Unknown action kind.')
  const promotion = PROMOTIONS.indexOf(option.promotion as typeof PROMOTIONS[number])
  if (promotion < 0) throw new RangeError('Unknown promotion.')
  const slot = option.cardSlot
  if (slot !== undefined && (!Number.isInteger(slot) || slot < 0 || slot > 2)) throw new RangeError('cardSlot must be 0, 1, 2 or absent.')
  out[offset] = kind
  out[offset + 1] = relativeSquare(option.from, viewer)
  out[offset + 2] = relativeSquare(option.to, viewer)
  out[offset + 3] = relativeSquare(option.target, viewer)
  out[offset + 4] = promotion
  out[offset + 5] = slot === undefined ? 0 : slot + 1
  out[offset + 6] = option.artifactId === undefined ? 0 : artifact(option.artifactId) + 1
  return out
}

/** The 39-feature action vector from a compact record. */
export function expandAction(record: Uint8Array, offset = 0, out = new Float32Array(ACTION_SIZE), outOffset = 0): Float32Array {
  out.fill(0, outOffset, outOffset + ACTION_SIZE)
  out[outOffset + record[offset]] = 1
  let position = outOffset + ACTION_KINDS.length
  for (let field = 1; field <= 3; field++, position += 3) writeCoordinates(out, position, record[offset + field])
  out[position + record[offset + 4]] = 1
  position += PROMOTIONS.length
  out[position + record[offset + 5]] = 1
  position += 4
  if (record[offset + 6]) out[position + record[offset + 6] - 1] = 1
  return out
}

/** The 39-feature action vector of a visible proposal, from `viewer`'s perspective. */
export function encodeAction(option: ActionOption, viewer: Color): Float32Array {
  return expandAction(compactAction(option, viewer))
}
