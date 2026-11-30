import { Chess, type Color, type Square } from 'chess.js'
import { ARTIFACTS, type ArtifactCard, type ArtifactDefinition, type ArtifactId } from '../../../game/artifacts.ts'
import { gamePositionKey, placementError } from '../../../game/artifactRules.ts'
import { createGameState } from '../../../game/state.ts'
import type { GameState } from '../../../game/types.ts'
import type { Observation } from '../../../simulation/protocol.ts'
import { inCheck } from './keys.ts'
import type { Random } from './random.ts'

/**
 * Determinizations: complete hypothetical game states consistent with ONE player's
 * private observation. They are built only from that observation plus samples
 * from public priors, never from the live state, its seed or the exact oracle.
 * Each world gets a fresh synthetic seed, so Gamble, Hunger and future card deals
 * resolve by the engine's own rules from new random draws (true odds), not the
 * real game's hidden rolls.
 *
 *   none: no hidden opponent effects, and search never plays the opponent's cards
 *         (an ablation like the alpha-beta AI's optimistic world);
 *   hand: opponent hand sampled (distinct cards, uniform as dealt);
 *   full: hand plus hidden opponent board artifacts drawn from `BeliefPrior`.
 * The opponent always holds as many cards as observed: hand sizes are public.
 */
export type BeliefMode = 'none' | 'hand' | 'full'

/** Hidden opponent artifact types the full belief samples, with their category. */
export const HIDDEN_TYPES = ['mine', 'freeze', 'bomb', 'wall', 'rescue-flag', 'phoenix-mark', 'kamikaze', 'hunger', 'phase'] as const
export type HiddenType = typeof HIDDEN_TYPES[number]

/**
 * Expected number of hidden opponent artifacts of each type on the board at a
 * decision, by round bucket and opponent hand size (cards still in hand). Fitted
 * from logged games (scripts/training/belief-prior.mjs); counts are drawn as Poisson.
 */
export type BeliefPrior = {
  format: 'wildcard-belief-prior'
  version: 1
  /** Lower bounds of round buckets, ascending (round r uses the last bound <= r). */
  roundBuckets: number[]
  /** lambda[type][bucket][handCount 0..3] */
  lambda: Record<HiddenType, number[][]>
  source?: string
}

const definitions = new Map<string, ArtifactDefinition>(ARTIFACTS.map(definition => [definition.id, definition]))
const definition = (id: string) => {
  const found = definitions.get(id)
  if (!found) throw new RangeError(`Unknown artifact ${id}.`)
  return found
}

/** The searcher's own information only: board, own hand, own artifacts and effects.
 * Opponent hand and hidden effects are absent. */
export function observedWorld(observation: Observation, seed: string): GameState {
  const viewer = observation.viewer
  const state = createGameState(seed)
  state.chess = new Chess(observation.fen)
  state.phase = observation.phase
  state.completedMoves = observation.completedTurns
  state.round = { currentRound: observation.currentRound, movesWithinRound: observation.completedTurns % 6,
    movesRemaining: { ...observation.movesRemaining }, currentPlayer: observation.toPlay }
  state.hands = { w: [], b: [] }
  state.hands[viewer] = observation.hand.map(card => ({
    id: `${seed}:hand:${card.slot}`, owner: viewer, locked: card.locked, pending: card.pending, definition: definition(card.artifactId),
  }))
  const pendingReverse = state.hands[viewer].find(card => card.pending && card.definition.id === 'reverse')
  for (const category of ['tiles', 'pieces'] as const) for (const item of observation.artifacts[category]) {
    const reverse = category === 'pieces' && item.artifactId === 'reverse'
    state.artifacts[category][item.square as Square] = {
      id: reverse && pendingReverse ? pendingReverse.id : `${seed}:${category}:${item.square}`, owner: item.owner,
      definition: definition(item.artifactId),
      // Placement turns are not observed. A pending Reverse seen in the Artifact Phase
      // was attached on an earlier turn (it can be activated now); one seen in the Move
      // Phase is assumed attached this turn (so it survives to the next).
      attachedAt: reverse && observation.phase === 'move' ? observation.completedTurns : Math.max(0, observation.completedTurns - 1),
      ...(item.armed !== undefined ? { armed: item.armed } : {}),
    }
  }
  for (const effect of observation.frozen) { state.frozen[effect.square as Square] = effect.untilRound; state.frozenBy[effect.square as Square] = effect.owner }
  for (const effect of observation.stasis) { state.stasis[effect.square as Square] = observation.completedTurns + effect.remainingMoves; state.stasisBy[effect.square as Square] = effect.owner }
  state.mimics = observation.mimics.map((link, index) => ({ id: `${seed}:mimic:${index}`, owner: link.owner, a: link.a as Square, b: link.b as Square }))
  state.pieceOrigins = Object.fromEntries(observation.origins.map(origin => [origin.square, origin.from]))
  state.actionLog = []
  state.positions = []
  return state
}

/** `count` distinct cards, uniformly: hands are dealt without replacement from all 15. */
export function sampleHand(owner: Color, count: number, random: Random, seed: string): ArtifactCard[] {
  const pool = [...ARTIFACTS]
  const cards: ArtifactCard[] = []
  for (let i = 0; i < Math.min(count, pool.length); i++) {
    const j = i + Math.floor(random() * (pool.length - i))
    ;[pool[i], pool[j]] = [pool[j], pool[i]]
    cards.push({ id: `${seed}:hidden-hand:${i}`, owner, definition: pool[i] })
  }
  return cards
}

function poisson(lambda: number, random: Random, cap: number) {
  if (!(lambda > 0)) return 0
  const limit = Math.exp(-lambda)
  let k = 0, p = random()
  while (p > limit && k < cap) { k++; p *= random() }
  return k
}

/** The same position with `player` to move in the Artifact Phase, for the engine's placement rules. */
function asPlacer(state: GameState, player: Color): GameState | null {
  const fields = state.chess.fen().split(' ')
  fields[1] = player; fields[3] = '-'
  try { return { ...state, chess: new Chess(fields.join(' ')), phase: 'artifact' } } catch { return null }
}

/** Place one hidden opponent artifact of `type` on a square the engine's placement rules allow. */
function placeHidden(state: GameState, placer: GameState, owner: Color, type: HiddenType, random: Random, id: string): boolean {
  const card: ArtifactCard = { id, owner, definition: definition(type as ArtifactId) }
  const squares: Square[] = []
  for (let file = 0; file < 8; file++) for (let rank = 1; rank <= 8; rank++) {
    const square = `${String.fromCharCode(97 + file)}${rank}` as Square
    // The engine's own placement rules: tiles need empty squares (so no Mine sits under a
    // piece that would have triggered it), walls avoid kings, attachments need own pieces.
    if (placementError(placer, card, square) === null) squares.push(square)
  }
  if (!squares.length) return false
  const square = squares[Math.floor(random() * squares.length)]
  const category = card.definition.type === 'Square' ? 'tiles' : 'pieces'
  state.artifacts[category][square] = { ...card, attachedAt: Math.max(0, state.completedMoves - 1), ...(type === 'rescue-flag' ? { armed: false } : {}) }
  placer.artifacts[category][square] = state.artifacts[category][square]
  return true
}

export function priorLambda(prior: BeliefPrior, type: HiddenType, round: number, handCount: number): number {
  let bucket = 0
  for (let index = 0; index < prior.roundBuckets.length; index++) if (round >= prior.roundBuckets[index]) bucket = index
  return prior.lambda[type]?.[bucket]?.[Math.max(0, Math.min(3, handCount))] ?? 0
}

export type WorldOptions = { belief: BeliefMode; prior?: BeliefPrior | null; random: Random; seed: string }

/**
 * A determinization consistent with `observation`: the observer's view of it equals
 * the observation (board, own cards and effects, hand counts and check). Hidden
 * samples that would change the observer's check status are dropped.
 */
export function sampleWorld(observation: Observation, { belief, prior, random, seed }: WorldOptions): GameState {
  const state = observedWorld(observation, seed)
  const opponent: Color = observation.viewer === 'w' ? 'b' : 'w'
  // The hand size is public, so every world holds that many cards (with `none`, search
  // never lets the opponent play them).
  state.hands[opponent] = sampleHand(opponent, observation.opponentHandCount, random, seed)
  if (belief === 'full' && prior) {
    state.artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
    const placer = asPlacer(state, opponent)
    if (placer) {
      placer.artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
      let index = 0
      for (const type of HIDDEN_TYPES) {
        const count = poisson(priorLambda(prior, type, observation.currentRound, observation.opponentHandCount), random, 3)
        for (let n = 0; n < count; n++) {
          const before = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
          if (!placeHidden(state, placer, opponent, type, random, `${seed}:hidden:${index++}`)) break
          // A hidden Phase ray could put the observer in check: the observation rules that out.
          if (inCheck(state) !== observation.check) { state.artifacts = before; placer.artifacts = { tiles: { ...before.tiles }, pieces: { ...before.pieces } } }
        }
      }
    }
  }
  if (observation.check && !inCheck(state) && belief !== 'none') explainCheck(state, opponent, random, seed)
  state.positions = [gamePositionKey(state)]
  return state
}

/** The observer is in check with no visible attacker: only a hidden enemy Phase ray
 * through the enemy's own pieces can cause that. Attach one to a slider that does. */
function explainCheck(state: GameState, opponent: Color, random: Random, seed: string) {
  state.artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
  const sliders = state.chess.board().flat().filter(piece => piece && piece.color === opponent && 'rbq'.includes(piece.type) && !state.artifacts.pieces[piece.square])
  for (let i = sliders.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [sliders[i], sliders[j]] = [sliders[j], sliders[i]] }
  for (const piece of sliders) {
    state.artifacts.pieces[piece!.square] = { id: `${seed}:hidden-phase`, owner: opponent, definition: definition('phase'), attachedAt: Math.max(0, state.completedMoves - 1) }
    if (inCheck(state)) return
    delete state.artifacts.pieces[piece!.square]
  }
}
