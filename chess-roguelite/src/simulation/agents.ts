import { Chess, type Color, type Square } from 'chess.js'
import type { ActionOption, Observation } from './protocol.ts'

/** Policies receive a private observation and optionally a narrower proposal list (e.g. minus rejections). */
export interface Agent {
  name: string
  choose(observation: Observation, proposals?: readonly ActionOption[]): string | null
}

function randomStream(key: string) {
  let seed = 2166136261
  for (const char of key) seed = Math.imul(seed ^ char.charCodeAt(0), 16777619)
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let value = Math.imul(seed ^ seed >>> 15, 1 | seed)
    value ^= value + Math.imul(value ^ value >>> 7, 61 | value)
    return ((value ^ value >>> 14) >>> 0) / 4294967296
  }
}

function playableActions(observation: Observation, proposals: readonly ActionOption[] = observation.actionCandidates) {
  if (observation.result.terminal || observation.viewer !== observation.toPlay) return []
  // Locks are hand-management controls, not moves. Baselines never resign or
  // repeatedly toggle a lock instead of advancing the match.
  return proposals.filter(action => action.kind !== 'lock' && action.kind !== 'resign')
}

export function createRandomAgent(seed: string): Agent {
  const random = randomStream(seed)
  return {
    name: 'random',
    choose(observation, proposals) {
      const actions = playableActions(observation, proposals)
      return actions.length ? actions[Math.floor(random() * actions.length)].id : null
    },
  }
}

type BoardPiece = Observation['board'][number]
const MATERIAL = { p: 1, n: 3, b: 3.25, r: 5, q: 9, k: 0 } as const
const coordinates = (square: string) => [square.charCodeAt(0) - 97, Number(square[1]) - 1] as const

function centre(square: string) {
  const [file, rank] = coordinates(square)
  return (7 - Math.abs(file - 3.5) - Math.abs(rank - 3.5)) / 7
}

/** Approximate public-board threats are scoring features, never move validation. */
function attacks(piece: BoardPiece, target: string, board: ReadonlyMap<string, BoardPiece>) {
  const [fromFile, fromRank] = coordinates(piece.square)
  const [toFile, toRank] = coordinates(target)
  const dx = toFile - fromFile
  const dy = toRank - fromRank
  if (!dx && !dy) return false
  if (piece.type === 'p') return Math.abs(dx) === 1 && dy === (piece.color === 'w' ? 1 : -1)
  if (piece.type === 'n') return Math.abs(dx) * Math.abs(dy) === 2
  if (piece.type === 'k') return Math.max(Math.abs(dx), Math.abs(dy)) === 1
  const diagonal = Math.abs(dx) === Math.abs(dy)
  const straight = !dx || !dy
  if (piece.type === 'b' && !diagonal || piece.type === 'r' && !straight || piece.type === 'q' && !diagonal && !straight) return false
  const stepFile = Math.sign(dx)
  const stepRank = Math.sign(dy)
  for (let file = fromFile + stepFile, rank = fromRank + stepRank; file !== toFile || rank !== toRank; file += stepFile, rank += stepRank) {
    const square = `${String.fromCharCode(97 + file)}${rank + 1}`
    if (board.has(square)) return false
  }
  return true
}

function threatened(square: string, by: Color, board: ReadonlyMap<string, BoardPiece>) {
  return [...board.values()].some(piece => piece.color === by && attacks(piece, square, board))
}

function moveScore(action: ActionOption, observation: Observation, board: ReadonlyMap<string, BoardPiece>) {
  const piece = board.get(action.from ?? '')
  if (!piece || !action.to) return -100
  const us = observation.viewer
  const enemy = us === 'w' ? 'b' : 'w'
  const captured = board.get(action.to)
  let gain = captured && captured.color !== us ? MATERIAL[captured.type] : 0
  const enPassant = observation.fen.split(' ')[3]
  if (piece.type === 'p' && !captured && enPassant === action.to && action.from?.[0] !== action.to[0]) gain += MATERIAL.p
  const promoted = action.promotion as keyof typeof MATERIAL | undefined
  if (promoted && promoted in MATERIAL) gain += MATERIAL[promoted] - MATERIAL.p
  const nextType = promoted && promoted in MATERIAL ? promoted : piece.type
  const nextBoard = new Map(board)
  nextBoard.delete(piece.square)
  nextBoard.set(action.to, { ...piece, square: action.to, type: nextType })
  const endangered = threatened(action.to, enemy, nextBoard)
  let score = gain * 10
  if (endangered && piece.type !== 'k') score -= MATERIAL[nextType] * 5
  if (threatened(piece.square, enemy, board) && !endangered) score += MATERIAL[piece.type] * 1.8
  score += (centre(action.to) - centre(piece.square)) * 0.8
  if (piece.type === 'p') {
    const advance = (Number(action.to[1]) - Number(piece.square[1])) * (us === 'w' ? 1 : -1)
    score += advance * 0.12
  }
  if (piece.type === 'k' && Math.abs(coordinates(action.to)[0] - coordinates(piece.square)[0]) === 2) score += 1.2
  const trap = observation.artifacts.tiles.find(tile => tile.square === action.to)
  const attachment = observation.artifacts.pieces.find(artifact => artifact.square === piece.square)
  if (trap?.artifactId === 'mine' && piece.type !== 'k' && attachment?.artifactId !== 'phoenix-mark') score -= MATERIAL[nextType] * 12
  return score
}

// Non-verbose SAN carries the same '#' suffix at a fraction of the cost (verbose
// Moves regenerate every legal move for each SAN and FEN). A king capture is only
// possible when the side not to move is in check; keep the exact verbose filter then.
function kingCapturable(preview: Chess) {
  const king = preview.board().flat().find(piece => piece?.type === 'k' && piece.color !== preview.turn())
  return !king || preview.isAttacked(king.square, preview.turn())
}
function mateInOne(preview: Chess) {
  if (!kingCapturable(preview)) return preview.moves().some(san => san.endsWith('#'))
  return preview.moves({ verbose: true }).some(move => move.captured !== 'k' && move.san.endsWith('#'))
}

function publicMateThreat(preview: Chess | null, observation: Observation) {
  if (!preview || observation.check || preview.isCheck()) return false
  const enemy = observation.viewer === 'w' ? 'b' : 'w'
  const king = observation.board.find(piece => piece.type === 'k' && piece.color === enemy)
  if (!king || preview.isAttacked(king.square as Square, observation.viewer)) return false
  const fields = observation.fen.split(' ')
  fields[1] = enemy; fields[3] = '-'
  // A public-board null-turn preview is a scoring hint, never a game action.
  try { return mateInOne(new Chess(fields.join(' '))) } catch { return false }
}

function standardMoveHint(preview: Chess | null, action: ActionOption, observation: Observation, balance: number, defendMate: boolean) {
  if (!preview || !action.from || !action.to || preview.get(action.to as Square)?.type === 'k') return 0
  const mine = observation.artifacts.tiles.some(tile => tile.square === action.to && tile.owner === observation.viewer && tile.artifactId === 'mine')
  const phoenix = observation.artifacts.pieces.some(artifact => artifact.square === action.from && artifact.owner === observation.viewer && artifact.artifactId === 'phoenix-mark')
  // A known lethal landing defeats the standard-chess check/mate prediction.
  // Hidden traps and more complex effects remain unknown to this public hint.
  if (mine && preview.get(action.from as Square)?.type !== 'k' && !phoenix) return 0
  let moved = false
  try {
    preview.move({ from: action.from, to: action.to, ...(action.promotion ? { promotion: action.promotion } : {}) })
    moved = true
    if (preview.isCheckmate()) return 1000
    if (balance > 0 && preview.isStalemate()) return -100
    let score = preview.isCheck() ? 0.5 : 0
    if (defendMate && mateInOne(preview)) score -= 250
    const enemy = observation.viewer === 'w' ? 'b' : 'w'
    const pieces = preview.board().flat().filter(piece => piece !== null)
    if (pieces.filter(piece => piece.color === enemy).length === 1 && pieces.some(piece => piece.color === observation.viewer && (piece.type === 'q' || piece.type === 'r'))) {
      // Conversion: restrict the bare king and bring our king closer. Stalemate
      // was excluded above; no task win or extra environment reward is invented.
      const king = pieces.find(piece => piece.type === 'k' && piece.color === observation.viewer)!
      const target = pieces.find(piece => piece.type === 'k' && piece.color === enemy)!
      const [x, y] = coordinates(king.square), [tx, ty] = coordinates(target.square)
      score += (8 - preview.moves().length) * 0.45 - (Math.abs(x - tx) + Math.abs(y - ty)) * 0.12
    }
    return score
  } catch {
    // Phase and other custom positions can reject an ordinary chess.js preview.
    // The action remains a proposal; only the shared engine adjudicates it.
    return 0
  } finally {
    if (moved) preview.undo()
  }
}

/** Heuristic prior for a card play, also used by the search agent to rank card options. */
export function artifactScore(action: ActionOption, observation: Observation, board: ReadonlyMap<string, BoardPiece>) {
  const us = observation.viewer
  const enemy = us === 'w' ? 'b' : 'w'
  const target = action.target ?? ''
  const piece = board.get(target)
  const value = piece ? MATERIAL[piece.type] : 0
  const threatenedTarget = piece ? threatened(target, piece.color === us ? enemy : us, board) : false
  const roundMoves = observation.movesRemaining.w + observation.movesRemaining.b
  const attachment = observation.artifacts.pieces.find(artifact => artifact.square === target)
  switch (action.artifactId) {
    case 'phoenix-mark': return piece ? 1 + value * 0.5 + (threatenedTarget ? 2 : 0) : -1
    case 'hunger': {
      if (!piece) return -1
      const capture = [...board.values()].some(other => other.color === enemy && attacks(piece, other.square, board))
      return 1 + (piece.type === 'p' ? 0.8 : 0.3) + (capture ? 3 : 0)
    }
    case 'kamikaze': return piece ? 1.3 + (threatenedTarget ? 2 : 0) - value * 0.08 : -1
    case 'stasis': return piece ? 0.8 + value * 0.35 + (threatenedTarget ? 0.8 : 0) : -1
    case 'bomb': return piece?.color === enemy ? value * (roundMoves <= 2 ? 1.4 : 0.55) : piece ? -value : 0.1
    case 'gamble': return piece?.type === 'p' ? 0.9 : piece?.type === 'r' ? -2 : -0.3
    case 'clear': {
      const immobilized = observation.frozen.some(effect => effect.square === target) || observation.stasis.some(effect => effect.square === target)
      if (piece?.color === us) return immobilized ? 2 + value * 0.3 : attachment ? -2 : -0.5
      return attachment ? 2 + value * 0.3 : immobilized ? -2 : -0.5
    }
    case 'castle-seal': {
      const rights = observation.fen.split(' ')[2] ?? '-'
      return (enemy === 'w' ? /[KQ]/ : /[kq]/).test(rights) ? 1.7 : -0.5
    }
    case 'phase': {
      if (!piece || piece.type === 'n') return -0.2
      const nearbyFriends = [...board.values()].filter(other => other.color === us && other.square !== target && Math.max(Math.abs(coordinates(other.square)[0] - coordinates(target)[0]), Math.abs(coordinates(other.square)[1] - coordinates(target)[1])) === 1).length
      return roundMoves / 6 + nearbyFriends * 0.35
    }
    case 'rescue-flag': return piece ? 1.2 + (piece.type === 'p' ? 0.35 : 0) - (threatenedTarget ? 0.5 : 0) : -1
    case 'reverse': return piece ? 0.7 + value * 0.06 : -1
    case 'mimic': return 0.7 + roundMoves * 0.04
    case 'mine':
    case 'freeze': {
      const enemyAccess = threatened(target, enemy, board) ? 1 : 0
      const friendlyAccess = threatened(target, us, board) ? 1 : 0
      return 0.4 + enemyAccess * 0.9 + centre(target) * 0.2 - (action.artifactId === 'mine' ? friendlyAccess * 0.6 : 0)
    }
    case 'wall': return 0.3 + (threatened(target, enemy, board) ? 0.35 : 0) + centre(target) * 0.15
    default: return 0.2
  }
}

export function createHeuristicAgent(seed: string): Agent {
  const random = randomStream(seed)
  return {
    name: 'heuristic',
    choose(observation, proposals) {
      const actions = playableActions(observation, proposals)
      if (!actions.length) return null
      const board = new Map(observation.board.map(piece => [piece.square, piece]))
      let preview: Chess | null = null
      try { preview = new Chess(observation.fen) } catch { /* Custom public positions retain the existing scoring fallback. */ }
      // Material is computed from the observable board. Each move adds its
      // estimated capture/promotion delta. A standard-chess preview adds hints;
      // scoring never resolves artifact effects or accesses authoritative state.
      const balance = observation.board.reduce((sum, piece) => sum + MATERIAL[piece.type] * (piece.color === observation.viewer ? 1 : -1), 0)
      const defendMate = publicMateThreat(preview, observation)
      const finishNow = observation.phase === 'artifact' && preview && preview.moves().some(san => san.endsWith('#')) && preview.moves({ verbose: true }).some(move => move.san.endsWith('#') && standardMoveHint(preview, { id: '', kind: 'move', from: move.from, to: move.to, ...(move.promotion ? { promotion: move.promotion } : {}) }, observation, balance, false) >= 1000)
      let best: ActionOption | undefined
      let bestScore = -Infinity
      for (const action of actions) {
        let score = 0
        if (action.kind === 'move') score = balance + moveScore(action, observation, board) + standardMoveHint(preview, action, observation, balance, defendMate)
        else if (action.kind === 'play') score = artifactScore(action, observation, board)
        else if (action.kind === 'activate') {
          const from = action.target ?? action.from
          const origin = observation.origins.find(entry => entry.square === from)
          score = from && origin ? moveScore({ ...action, from, to: origin.from }, observation, board) - 0.4 : -1
        }
        else if (action.kind === 'skip') score = finishNow ? 2000 : 0.25
        score += random() * 0.02
        if (score > bestScore) { best = action; bestScore = score }
      }
      return best?.id ?? null
    },
  }
}
