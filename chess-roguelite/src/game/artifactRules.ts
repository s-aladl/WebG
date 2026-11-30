import { phaseMoves, isPhaseMove, phaseAttacksKing } from './phase.ts'
import { rescueDeparture, rescueLanding, rescueDeath } from './rescue.ts'
import { mirrorSquare, mirroredMove, mimicTargetError } from './mimic.ts'
import { Chess, Move, type Color, type PieceSymbol, type Square } from 'chess.js'
import { artifactRoll, type ArtifactCard } from './artifacts.ts'
import type { ArtifactAction, GameState } from './types.ts'
export type { ArtifactBoard, ArtifactAction } from './types.ts'
export const emptyArtifactBoard = () => ({ tiles: {}, pieces: {} })
export const positionKey = (chess: Chess) => chess.fen().split(' ').slice(0, 4).join(' ')
export function safeFor(chess: Chess, color: Color, artifacts?: GameState['artifacts']) {
  const kings = chess.board().flat().filter(piece => piece?.type === 'k')
  const king = kings.find(piece => piece?.color === color)
  return kings.length === 2 && !!king && !chess.isAttacked(king.square, color === 'w' ? 'b' : 'w') && (!artifacts || !phaseAttacksKing(chess, artifacts, color))
}
function reload(chess: Chess) {
  const fields = chess.fen().split(' ')
  // A mine can destroy a double-stepping pawn: never retain a ghost en-passant target.
  if (fields[3] !== '-') {
    const capturedSquare = `${fields[3][0]}${fields[1] === 'w' ? '5' : '4'}` as Square
    const pawn = chess.get(capturedSquare)
    // An occupied target is never valid; chess.js would erase its occupant.
    if (!pawn || pawn.type !== 'p' || pawn.color === fields[1] || chess.get(fields[3] as Square)) fields[3] = '-'
  }
  return new Chess(fields.join(' '))
}
function wall(state: GameState, square: Square) { return state.artifacts.tiles[square]?.definition.id === 'wall' }
function wallBlocks(state: GameState, move: Move) {
  if (wall(state, move.to)) return true
  if (move.isKingsideCastle() || move.isQueensideCastle()) {
    const rank = move.from[1]
    const squares = move.isKingsideCastle() ? ['f','g','h'] : ['b','c','d','a']
    if (squares.some(file => wall(state, `${file}${rank}` as Square))) return true
    const rook = `${move.isKingsideCastle() ? 'h' : 'a'}${rank}` as Square
    if (state.frozen[rook] || state.stasis[rook]) return true
  }
  if (move.piece === 'n') return false
  const dx = Math.sign(move.to.charCodeAt(0) - move.from.charCodeAt(0))
  const dy = Math.sign(Number(move.to[1]) - Number(move.from[1]))
  let x = move.from.charCodeAt(0) + dx, y = Number(move.from[1]) + dy
  while (x !== move.to.charCodeAt(0) || y !== Number(move.to[1])) {
    if (wall(state, `${String.fromCharCode(x)}${y}` as Square)) return true
    x += dx; y += dy
  }
  return false
}

// A completed turn can be a chess move or a checking artifact. Resolve their
// round-end effects identically, without moving a piece or advancing counters.
function resolveTurnEnd(state: GameState, chess: Chess) {
  const artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
  const frozen = { ...state.frozen }, frozenBy = { ...state.frozenBy }
  const stasis = { ...state.stasis }, stasisBy = { ...state.stasisBy }, pieceOrigins = { ...state.pieceOrigins }
  let mimics = [...state.mimics]
  const actions: ArtifactAction[] = []
  const record = (card: ArtifactCard, square: Square, message: string, type: ArtifactAction['type'] = 'activated') => actions.push({ type, artifactId: card.id, square, message })
  if ((state.completedMoves + 1) % 6 === 0) {
    mimics = []
    for (const [square, card] of Object.entries(artifacts.pieces)) if (card?.definition.id === 'phase') {
      delete artifacts.pieces[square as Square]
      record(card, square as Square, 'Phase faded at the end of the round.', 'expired')
    }
    for (const [square, card] of Object.entries(artifacts.tiles)) if (card?.definition.id === 'wall') {
      delete artifacts.tiles[square as Square]; record(card, square as Square, 'Wall expired at the end of the round.', 'expired')
    }
    let destroyed = false
    for (const [key, bomb] of Object.entries(artifacts.tiles)) {
      if (bomb?.definition.id !== 'bomb') continue
      const square = key as Square, piece = chess.get(square)
      delete artifacts.tiles[square]
      if (!piece) record(bomb, square, `Bomb detonated on empty square ${square}.`)
      else if (piece.type === 'k' || piece.type === 'q') record(bomb, square, `Bomb detonated on ${square}; kings and queens are immune.`)
      else if (artifacts.pieces[square]?.definition.id === 'phoenix-mark') {
        const mark = artifacts.pieces[square]!
        delete artifacts.pieces[square]
        record(mark, square, `Phoenix Mark prevented death from Bomb on ${square}.`)
        record(bomb, square, `Bomb on ${square} was consumed.`)
      } else {
        chess.remove(square); delete artifacts.pieces[square]; delete pieceOrigins[square]; delete frozen[square]; delete frozenBy[square]; delete stasis[square]; delete stasisBy[square]
        destroyed = true
        record(bomb, square, `Bomb destroyed the piece on ${square} at round end.`)
        rescueDeath(chess, artifacts, piece, actions)
      }
    }
    if (destroyed) { const fields = chess.fen().split(' '); fields[4] = '0'; chess.load(fields.join(' ')) }
    for (const square of Object.keys(frozen)) { delete frozen[square as Square]; delete frozenBy[square as Square] }
  }
  for (const [square, expires] of Object.entries(stasis)) if (expires! <= state.completedMoves + 1) { delete stasis[square as Square]; delete stasisBy[square as Square] }
  let result: Chess
  try { result = reload(chess) } catch { return null }
  mimics = mimics.filter(link => result.get(link.a) && result.get(link.b))
  return { chess: result, artifacts, mimics, frozen, frozenBy, stasis, stasisBy, pieceOrigins, actions }
}

export function finishTurnEffects(state: GameState) {
  return resolveTurnEnd(state, new Chess(state.chess.fen()))
}

// Standard candidates use chess.js. Phase candidates explicitly extend friendly-blocker traversal.
function simulateSingleMove(state: GameState, move: Move, forced = false, finish = true) {
  // Never allow king capture, including hypothetical or externally supplied
  // positions. Every effect/FEN reload requires both kings to exist.
  if (state.chess.get(move.to)?.type === 'k') return null
  if (!forced && (state.frozen[move.from] || state.stasis[move.from] || wallBlocks(state, move))) return null
  const fen = state.chess.fen()
  const artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
  const stasis = { ...state.stasis }
  const frozenBy = { ...state.frozenBy }, stasisBy = { ...state.stasisBy }
  const frozen = { ...state.frozen }, origins = { ...state.pieceOrigins }
  let mimics = [...state.mimics]
  const breakLinks = (...squares: Square[]) => { mimics = mimics.filter(link => !squares.includes(link.a) && !squares.includes(link.b)) }
  if (!forced && (move.isKingsideCastle() || move.isQueensideCastle())) {
    for (const square of [move.from, `${move.isKingsideCastle() ? 'f' : 'd'}${move.from[1]}` as Square, move.to]) {
      const transit = new Chess(fen); transit.remove(move.from); transit.put({ type: 'k', color: move.color }, square)
      if (phaseAttacksKing(transit, state.artifacts, move.color)) return null
    }
  }
  const actions: ArtifactAction[] = []
  const record = (card: ArtifactCard, square: Square, message: string, type: ArtifactAction['type'] = 'activated') => actions.push({ type, artifactId: card.id, square, message })
    const preventDeath = (square: Square, cause: string) => {
      const mark = artifacts.pieces[square]
      if (mark?.definition.id !== 'phoenix-mark') return false
      delete artifacts.pieces[square]
      breakLinks(move.from, move.to, square)
      record(mark, square, `Phoenix Mark prevented death from ${cause} on ${square}.`)
      return true
    }

  const captureSquare = (move.isEnPassant() ? `${move.to[0]}${move.from[1]}` : move.to) as Square
  const capturedPiece = move.captured ? state.chess.get(captureSquare) : undefined
  const defender = move.captured ? artifacts.pieces[captureSquare] : undefined
  const phoenix = defender?.definition.id === 'phoenix-mark'
  // A chess.js-generated move already carries chess.js's own resulting position.
  // Starting from it avoids move(), which regenerates every legal move (and SAN)
  // to re-find this one. Other descriptors use move(). Pawn double steps also use
  // move(): chess.js keeps an internal en passant square (omitted from FEN while
  // pinned) that later put/remove can expose.
  const applied = !forced && !phoenix && !isPhaseMove(move) && !!move.after && !move.isBigPawn() && move.before === fen
  let chess: Chess
  try { chess = new Chess(applied ? move.after : fen) } catch { return null }
  if (phoenix) {
    // An explicit spent turn, not an invalid chess.js move: no pieces relocate.
    breakLinks(move.from, captureSquare)
    delete artifacts.pieces[captureSquare]
    const fields = chess.fen().split(' ')
    if (!forced) fields[1] = move.color === 'w' ? 'b' : 'w'; fields[3] = '-'
    if (!forced) fields[4] = String(Number(fields[4]) + 1)
    if (!forced && move.color === 'b') fields[5] = String(Number(fields[5]) + 1)
    chess.load(fields.join(' '))
    record(defender, captureSquare, 'Phoenix Mark prevented the capture. The attacker spent its chess move.')
  } else {
    if (forced) {
      const bearer = chess.get(move.from), occupant = chess.get(move.to)
      // Forced mirrors may pass walls but never land on one: the whole paired action is illegal.
      if (!bearer || bearer.type === 'k' || occupant?.type === 'k' || wall(state, move.to)) return null
      chess.remove(move.to); chess.remove(move.from)
      if (!chess.put({ color: bearer.color, type: move.promotion ?? bearer.type }, move.to)) return null
      const fields = chess.fen().split(' '); fields[3] = '-'
      if (move.captured || bearer.type === 'p') fields[4] = '0'
      chess.load(fields.join(' '))
    } else {
      if (isPhaseMove(move)) {
        // Custom relocation preserves every bypassed piece. No fabricated chess.js move.
        const bearer = chess.get(move.from), occupant = chess.get(move.to)
        if (!bearer || occupant?.color === bearer.color || occupant?.type === 'k') return null
        const fields = chess.fen().split(' ')
        chess.remove(move.to); chess.remove(move.from)
        if (!chess.put({ color: bearer.color, type: move.promotion ?? bearer.type }, move.to)) return null
        const after = chess.fen().split(' ')
        after[1] = move.color === 'w' ? 'b' : 'w'
        // Every Phase pawn step crosses an occupied friendly square, so it never
        // creates an en passant target (chess.js would capture onto that piece).
        after[3] = '-'
        after[4] = move.captured || move.piece === 'p' ? '0' : String(Number(fields[4]) + 1)
        after[5] = String(Number(fields[5]) + (move.color === 'b' ? 1 : 0))
        chess.load(after.join(' '))
      } else {
        if (!applied) try { chess.move({ from: move.from, to: move.to, promotion: move.promotion }) } catch { return null }
      }
    }
    rescueDeparture(artifacts, move.from, move.color, actions)
    rescueLanding(artifacts, move.to, move.color, actions)
    if (move.captured) {
      breakLinks(captureSquare)
      if (defender) record(defender, captureSquare, `${defender.definition.name} was consumed with its captured piece.`, 'removed')
    delete artifacts.pieces[captureSquare]; delete frozen[captureSquare]; delete frozenBy[captureSquare]; delete stasis[captureSquare]; delete stasisBy[captureSquare]; delete origins[captureSquare]
      if (capturedPiece) rescueDeath(chess, artifacts, capturedPiece, actions)
    }
    const relocate = (from: Square, to: Square) => {
      rescueDeparture(artifacts, from, move.color, actions)
      rescueLanding(artifacts, to, move.color, actions)
      const attached = artifacts.pieces[from]; delete artifacts.pieces[from]
      if (attached) artifacts.pieces[to] = attached
      const frozenUntil = frozen[from], stoppedUntil = stasis[from]
      const freezeOwner = frozenBy[from], stasisOwner = stasisBy[from]
      delete frozen[from]; delete stasis[from]; if (frozenUntil) frozen[to] = frozenUntil; if (stoppedUntil) stasis[to] = stoppedUntil
      delete frozenBy[from]; delete stasisBy[from]; if (frozenUntil && freezeOwner) frozenBy[to] = freezeOwner; if (stoppedUntil && stasisOwner) stasisBy[to] = stasisOwner
      mimics = mimics.map(link => ({ ...link, a: link.a === from ? to : link.a, b: link.b === from ? to : link.b }))
      delete origins[from]; origins[to] = from
    }
    relocate(move.from, move.to)
    const landings: Square[] = [move.to]
    if (move.isKingsideCastle() || move.isQueensideCastle()) {
      const rank = move.from[1]
      const from = `${move.isKingsideCastle() ? 'h' : 'a'}${rank}` as Square
      const to = `${move.isKingsideCastle() ? 'f' : 'd'}${rank}` as Square
      relocate(from, to); landings.push(to)
    }
    if (defender?.definition.id === 'kamikaze' && move.piece !== 'k' && !preventDeath(move.to, 'Kamikaze')) {
      const dead = chess.get(move.to)!
      chess.remove(move.to); breakLinks(move.to); delete artifacts.pieces[move.to]; delete origins[move.to]; delete frozen[move.to]; delete frozenBy[move.to]; delete stasis[move.to]; delete stasisBy[move.to]
      record(defender, move.to, 'Kamikaze destroyed both the captured piece and its attacker.')
      rescueDeath(chess, artifacts, dead, actions)
    } else if (defender?.definition.id === 'kamikaze' && move.piece === 'k') record(defender, move.to, 'Kamikaze was consumed; the attacking king is immune.')
    for (const square of landings) {
      const tile = artifacts.tiles[square], piece = chess.get(square)
      if (!tile || !piece) continue
      if (tile.definition.id === 'mine' && piece.type !== 'k') {
        delete artifacts.tiles[square]
        if (preventDeath(square, 'Mine')) { record(tile, square, `Mine on ${square} was consumed.`); continue }
        chess.remove(square); breakLinks(square); delete artifacts.pieces[square]; delete origins[square]; delete frozen[square]; delete frozenBy[square]; delete stasis[square]; delete stasisBy[square]
        record(tile, square, `Mine destroyed the piece on ${square}.`)
        rescueDeath(chess, artifacts, piece, actions)
      } else if (tile.definition.id === 'freeze' && tile.owner !== piece.color) {
        frozen[square] = state.round.currentRound; frozenBy[square] = tile.owner; delete artifacts.tiles[square]
        record(tile, square, `Freeze froze the piece on ${square} until this round ends.`)
      }
    }
  }
  const hunger = artifacts.pieces[move.to]
  const survivor = chess.get(move.to)
  if (!phoenix && capturedPiece && capturedPiece.color !== move.color && survivor?.color === move.color && hunger?.definition.id === 'hunger') {
    const upgrade = move.promotion ? survivor.type : move.piece === 'p'
      ? (['n', 'b', 'r'] as const)[Math.floor(artifactRoll(`${state.seed}:hunger:${hunger.id}`) * 3)]
      : 'q'
    // Preserve normal promotion choices; Hunger never downgrades a promotion.
    chess.put({ color: survivor.color, type: upgrade }, move.to)
    delete artifacts.pieces[move.to]
    const names = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' }
    record(hunger, move.to, `Hunger fed on the capture: the piece on ${move.to} is now a ${names[upgrade]}.`)
  }
  const pending = { chess, artifacts, mimics, frozen, frozenBy, stasis, stasisBy, pieceOrigins: origins }
  let result: ReturnType<typeof resolveTurnEnd>
  try { result = finish ? resolveTurnEnd({ ...state, ...pending }, chess) : { ...pending, chess: reload(chess), actions: [] } } catch { return null }
  if (!result || (forced ? result.chess.board().flat().filter(p => p?.type === 'k').length !== 2 : !safeFor(result.chess, move.color, result.artifacts))) return null
  return { ...result, mimics: result.mimics.filter(link => result.chess.get(link.a) && result.chess.get(link.b)), actions: [...actions, ...result.actions] }
}
export function simulateMove(state: GameState, move: Move) {
  const link = state.mimics.find(link => link.a === move.from || link.b === move.from)
  // Castling also moves a potentially linked rook.
  const rookFrom = move.isKingsideCastle() ? `h${move.from[1]}` : move.isQueensideCastle() ? `a${move.from[1]}` : null
  const rookLink = rookFrom ? state.mimics.find(link => link.a === rookFrom || link.b === rookFrom) : undefined
  const active = link ?? rookLink
  if (!active) return simulateSingleMove(state, move)
  const first = simulateSingleMove(state, move, false, false)
  if (!first) return null
  if (!first.mimics.some(link => link.id === active.id)) return simulateSingleMove(state, move)
  const source = (link ? move.from : rookFrom) as Square
  const destination = (link ? move.to : `${move.isKingsideCastle() ? 'f' : 'd'}${move.from[1]}`) as Square
  const partner = active.a === source ? active.b : active.a
  const nextState = { ...state, ...first }
  const mirror = mirroredMove(nextState, partner, mirrorSquare(destination), move)
  if (!mirror) return null
  const second = simulateSingleMove(nextState, mirror, true, true)
  if (!second || !safeFor(second.chess, move.color, second.artifacts)) return null
  return { ...second, actions: [...first.actions, { type: 'activated' as const, artifactId: active.id, square: mirror.to, message: `Mimic mirrored ${source}–${destination} as ${partner}–${mirror.to}.` }, ...second.actions] }
}
// Keyed by content, not object identity: the signature lists every input of the
// computation (hands, phase, history and positions do not affect it). Distinct
// objects with equal content, such as a private projection without hidden enemy
// effects, share one result. Tools/tests that edit a fixture in place change the key.
const moveCache = new Map<string, Move[]>()
const MOVE_CACHE_LIMIT = 64
// chess.js builds each verbose Move's SAN by regenerating every legal move, so a
// verbose list costs O(n²). Rules never read SAN. Build the same Move objects the
// way chess.js's own Move constructor does (its documented internal hooks), but
// compute SAN lazily on first read. If those internals are unavailable, use the
// public verbose list. A regression test asserts field-for-field equality.
type InternalMove = { color: Color; from: number; to: number; piece: PieceSymbol; captured?: PieceSymbol; promotion?: PieceSymbol; flags: number }
type ChessInternals = { _moves?: (options: { legal: boolean }) => InternalMove[]; _makeMove?: (move: InternalMove) => void; _undoMove?: () => unknown }
const FLAG_LETTERS = [[1, 'n'], [2, 'c'], [4, 'b'], [8, 'e'], [16, 'p'], [32, 'k'], [64, 'q'], [128, '-']] as const
const algebraic = (square: number) => 'abcdefgh'[square & 0xf] + '87654321'[square >> 4]
const LAZY_MOVE: Move = Object.create(Move.prototype, {
  san: { configurable: true, enumerable: false, get(this: Move) { return new Chess(this.before).move({ from: this.from, to: this.to, promotion: this.promotion }).san } },
})
function generateMoves(chess: Chess): Move[] {
  const internals = chess as unknown as ChessInternals
  if (typeof internals._moves !== 'function' || typeof internals._makeMove !== 'function' || typeof internals._undoMove !== 'function') return chess.moves({ verbose: true })
  const before = chess.fen()
  return internals._moves({ legal: true }).map(internal => {
    const move = Object.create(LAZY_MOVE) as Record<string, unknown>
    move.color = internal.color; move.piece = internal.piece
    move.from = algebraic(internal.from); move.to = algebraic(internal.to)
    move.lan = `${move.from}${move.to}`; move.before = before
    internals._makeMove!(internal); move.after = chess.fen(); internals._undoMove!()
    move.flags = FLAG_LETTERS.filter(([bit]) => internal.flags & bit).map(([, letter]) => letter).join('')
    if (internal.captured) move.captured = internal.captured
    if (internal.promotion) { move.promotion = internal.promotion; move.lan = `${move.lan}${internal.promotion}` }
    return move as unknown as Move
  })
}
// Standard candidates depend only on the FEN: full-state status, the private
// projection and lookahead share them even when artifact effects differ.
const standardCache = new Map<string, readonly Move[]>()
export function standardMoves(chess: Chess): readonly Move[] {
  const fen = chess.fen()
  let moves = standardCache.get(fen)
  if (!moves) {
    moves = generateMoves(chess)
    standardCache.set(fen, moves)
    if (standardCache.size > MOVE_CACHE_LIMIT) standardCache.delete(standardCache.keys().next().value!)
  }
  return moves
}
const moveSignature = (state: GameState) => JSON.stringify([state.chess.fen(), state.seed, state.completedMoves, state.round.currentRound,
    state.artifacts, state.mimics, state.frozen, state.frozenBy, state.stasis, state.stasisBy, state.pieceOrigins])
/** Every move the Chess Move Phase could allow, before artifact effects and king
 * safety: chess.js moves plus Phase moves. A proposal is legal exactly when
 * `simulateMove(state, move)` is non-null; `candidateMoves` is that filter. Search
 * uses proposals to resolve only the moves it actually tries. */
export function moveProposals(state: GameState): Move[] {
  return [...standardMoves(state.chess), ...phaseMoves(state)]
}
export function candidateMoves(state: GameState, square?: string) {
  if (square && !/^[a-h][1-8]$/.test(square)) return []
  const signature = moveSignature(state)
  let moves = moveCache.get(signature)
  if (moves) { moveCache.delete(signature); moveCache.set(signature, moves) }
  else {
    const results = new Map<string, Simulation>()
    moves = moveProposals(state).filter(move => {
      const result = simulateMove(state, move)
      if (result) results.set(simulationKey(move), result)
      return result !== null
    })
    moveCache.set(signature, moves); simulations.set(signature, results)
    if (moveCache.size > MOVE_CACHE_LIMIT) { const oldest = moveCache.keys().next().value!; moveCache.delete(oldest); simulations.delete(oldest) }
  }
  // Keep the internal cache private even if a caller edits a returned descriptor.
  return moves.filter(move => !square || move.from === square)
    .map(move => Object.assign(Object.create(Object.getPrototypeOf(move)) as Move, move))
}
// Legality filtering already resolved every candidate. Reuse that resolution when
// one is applied, instead of simulating the same move twice. Mutable maps are
// copied per use so states never share them; Chess instances are never mutated.
type Simulation = NonNullable<ReturnType<typeof simulateMove>>
const simulations = new Map<string, Map<string, Simulation>>()
const simulationKey = (move: Move) => `${move.from}${move.to}${move.promotion ?? ''}${isPhaseMove(move) ? ':phase' : ''}`
export function simulateCandidate(state: GameState, move: Move): Simulation | null {
  const known = simulations.get(moveSignature(state))?.get(simulationKey(move))
  if (!known) return simulateMove(state, move)
  return { ...known, artifacts: { tiles: { ...known.artifacts.tiles }, pieces: { ...known.artifacts.pieces } }, mimics: [...known.mimics],
    frozen: { ...known.frozen }, frozenBy: { ...known.frozenBy }, stasis: { ...known.stasis }, stasisBy: { ...known.stasisBy },
    pieceOrigins: { ...known.pieceOrigins }, actions: [...known.actions] }
}
// The capturing subset of candidateMoves, using the identical legality predicate.
// Quiescence search needs only these, so it avoids simulating every quiet move.
export function candidateCaptures(state: GameState) {
  const signature = moveSignature(state)
  const known = moveCache.get(signature)
  const pool = known ?? moveProposals(state)
  return pool.filter(move => move.captured && (known || simulateMove(state, move) !== null))
    .map(move => Object.assign(Object.create(Object.getPrototypeOf(move)) as Move, move))
}
export function placementError(state: GameState, card: ArtifactCard, square: string): string | null {
  if (state.phase !== 'artifact') return 'Artifacts must be played during the Artifact Phase.'
  if (card.owner !== state.chess.turn()) return 'You can only place artifacts on your own turn.'
  if (!/^[a-h][1-8]$/.test(square)) return 'Choose a board square.'
  const target = square as Square, piece = state.chess.get(target)
  if (card.pending) return 'This Reverse is already attached; activate it on your next turn.'
  if (card.definition.id === 'castle-seal') return 'Castle Seal plays instantly without a target.'
  if (card.definition.id === 'clear') return piece ? null : 'Clear requires a piece on the target square.'
  if (card.definition.id === 'mimic') return mimicTargetError(state, target, card.owner)
  if (card.definition.id === 'gamble') {
    if (!piece || piece.color !== card.owner) return 'Gamble requires one of your own pieces.'
    if (piece.type === 'k' || piece.type === 'q') return 'Gamble cannot target kings or queens.'
    // Validate the lethal outcome too, so target highlights do not reveal the random roll.
    if (state.artifacts.pieces[target]?.definition.id !== 'phoenix-mark') {
      const possible = new Chess(state.chess.fen()); possible.remove(target)
      if (!safeFor(possible, card.owner, state.artifacts)) return 'Deleting that piece could leave your king in check.'
    } else if (!safeFor(state.chess, card.owner, state.artifacts)) return 'Resolve check before using Gamble.'
    return null
  }
  if (card.definition.id === 'stasis') {
    if (!piece || piece.color === card.owner) return 'Stasis requires an enemy piece.'
    if (piece.type === 'k') return 'Kings cannot be targeted by Stasis.'
    if (state.stasis[target]) return 'That piece is already stopped by Stasis.'
    return null
  }
  if (card.definition.id === 'rescue-flag') {
    if (!piece || piece.color !== card.owner) return 'Place Rescue Flag under one of your own pieces.'
    if (state.artifacts.tiles[target]) return 'That square already has a square artifact.'
    return null
  }
  if (card.definition.id === 'bomb') {
    if (piece?.type === 'k' || piece?.type === 'q') return 'Bomb cannot be placed on a king or queen.'
    if (state.artifacts.tiles[target]) return 'That square already has a square artifact.'
    return null
  }
  if (card.definition.id === 'wall' && state.chess.board().flat().some(other => other?.type === 'k' &&
    Math.max(Math.abs(other.square.charCodeAt(0) - target.charCodeAt(0)), Math.abs(Number(other.square[1]) - Number(target[1]))) === 1)) {
    return 'Walls cannot be placed next to a king.'
  }
  if (card.definition.type === 'Square') {
    if (piece) return 'Square artifacts require an empty square.'
    if (state.artifacts.tiles[target]) return 'That square already has a square artifact.'
  } else {
    if (!piece || piece.color !== card.owner) return 'Choose one of your own pieces.'
    if (piece.type === 'k') return 'Kings cannot carry artifacts.'
    if (card.definition.id === 'hunger' && piece.type === 'q') return 'Queens cannot receive Hunger.'
    if (state.artifacts.pieces[target]) return 'That piece already carries an artifact.'
  }
  return null
}
export function reversePiece(state: GameState, square: string) {
  if (state.phase !== 'artifact' || !/^[a-h][1-8]$/.test(square)) return null
  const from = square as Square, attached = state.artifacts.pieces[from], piece = state.chess.get(from), to = state.pieceOrigins[from]
  if (!attached || attached.definition.id !== 'reverse' || attached.owner !== state.chess.turn() || attached.attachedAt >= state.completedMoves || !piece || piece.color !== attached.owner || !to || state.chess.get(to) || wall(state, to) || state.frozen[from] || state.stasis[from]) return null
  const chess = new Chess(state.chess.fen())
  chess.remove(from); chess.put(piece, to)
  // Reverse is a relocation, not a chess move. Clear en passant; never restore lost castling rights.
  const fields = chess.fen().split(' '); fields[3] = '-'
  let result: Chess
  try { result = new Chess(fields.join(' ')) } catch { return null }
  if (!safeFor(result, piece.color, state.artifacts)) return null
  const artifacts = { tiles: { ...state.artifacts.tiles }, pieces: { ...state.artifacts.pieces } }
  delete artifacts.pieces[from]
  const pieceOrigins = { ...state.pieceOrigins }; delete pieceOrigins[from]; pieceOrigins[to] = from
  // Reverse relocates its bearer without landing effects, but an active Mimic still follows.
  const action: ArtifactAction = { type: 'activated', artifactId: attached.id, square: to, message: `Reverse returned the piece from ${from} to ${to}.` }
  const rescueActions: ArtifactAction[] = []
  rescueDeparture(artifacts, from, piece.color, rescueActions)
  rescueLanding(artifacts, to, piece.color, rescueActions)
  const active = state.mimics.find(link => link.a === from || link.b === from)
  const mimics = state.mimics.map(link => ({ ...link, a: link.a === from ? to : link.a, b: link.b === from ? to : link.b }))
  if (active) {
    const nextState = { ...state, chess: result, artifacts, pieceOrigins, mimics }
    const partner = active.a === from ? active.b : active.a
    const mirror = mirroredMove(nextState, partner, mirrorSquare(to), {} as Move)
    if (!mirror) return null
    const resolved = simulateSingleMove(nextState, mirror, true, false)
    if (!resolved || !safeFor(resolved.chess, piece.color, resolved.artifacts)) return null
    return { ...resolved, action, actions: [action, ...rescueActions, ...resolved.actions] }
  }
  return { chess: result, artifacts, pieceOrigins, mimics, frozen: state.frozen, frozenBy: state.frozenBy, stasis: state.stasis, stasisBy: state.stasisBy, action, actions: [action, ...rescueActions] }
}

// Repetition includes gameplay-relevant artifact state, not card instance IDs or hands.
export function gamePositionKey(state: GameState) {
  const entries = (category: 'tiles' | 'pieces') => Object.entries(state.artifacts[category]).sort(([a],[b]) => a.localeCompare(b)).map(([square, card]) => [square, card!.owner, card!.definition.id, card!.definition.id === 'rescue-flag' ? !!card!.armed : null, card!.definition.id === 'reverse' ? [state.pieceOrigins[square as Square], card!.attachedAt < state.completedMoves] : null])
  const temporary = Object.values(state.artifacts.tiles).some(card => (card?.definition.id === 'wall' || card?.definition.id === 'bomb')) || Object.values(state.artifacts.pieces).some(card => card?.definition.id === 'phase') || Object.keys(state.frozen).length > 0
  return `${positionKey(state.chess)}:${JSON.stringify([entries('tiles'), entries('pieces'), Object.keys(state.frozen).sort().map(square => [square, state.frozenBy[square as Square] ?? null]), (temporary || state.mimics.length) ? state.completedMoves % 6 : null, state.mimics.map(link => [link.a, link.b]).sort(), Object.entries(state.stasis).sort(([a],[b]) => a.localeCompare(b)).map(([square, expires]) => [square, expires! - state.completedMoves, state.stasisBy[square as Square] ?? null])])}`
}











// Clear removes effects on the piece, never square artifacts or its permanent piece type.
export function clearPieceEffects(state: GameState, square: Square) {
  const pieces = { ...state.artifacts.pieces }, frozen = { ...state.frozen }, stasis = { ...state.stasis }
  const frozenBy = { ...state.frozenBy }, stasisBy = { ...state.stasisBy }
  delete pieces[square]; delete frozen[square]; delete frozenBy[square]; delete stasis[square]; delete stasisBy[square]
  return { artifacts: { ...state.artifacts, pieces }, frozen, frozenBy, stasis, stasisBy,
    mimics: state.mimics.filter(link => link.a !== square && link.b !== square) }
}




