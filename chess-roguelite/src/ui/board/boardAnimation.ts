import type { Chess, Move } from 'chess.js'

// Presentation-only planning for board animations. Nothing here touches game
// state or rules: it compares two rendered boards and returns what to draw.

/** square -> piece code as rendered, e.g. { e4: 'wP' } */
export type BoardPieces = Record<string, string>
/** A known movement (from the engine's last move); `instant` when the user already dragged it there. */
export type MoveHint = { from: string; to: string; instant?: boolean }
export type Slide = { from: string; to: string; piece: string; fadeAtEnd: boolean }
export type AnimationPlan = {
  slides: Slide[]
  /** Pieces that disappear (captures, Mine, Bomb, Kamikaze, Gamble deletion...). */
  fades: { square: string; piece: string }[]
  /** Squares whose new piece fades in (revivals, upgrades, promotions, in-place changes). */
  appears: string[]
}

export function boardPieces(chess: Chess): BoardPieces {
  const pieces: BoardPieces = {}
  for (const piece of chess.board().flat()) if (piece) pieces[piece.square] = `${piece.color}${piece.type.toUpperCase()}`
  return pieces
}

/** Hints for a new chess move: the mover, plus the rook when castling. */
export function moveHints(previous: Move | undefined, current: Move | undefined): MoveHint[] {
  if (!current || current === previous) return []
  const hints: MoveHint[] = [{ from: current.from, to: current.to }]
  const rank = current.from[1]
  if (current.isKingsideCastle()) hints.push({ from: `h${rank}`, to: `f${rank}` })
  if (current.isQueensideCastle()) hints.push({ from: `a${rank}`, to: `d${rank}` })
  return hints
}

const distance = (a: string, b: string) => Math.max(Math.abs(a.charCodeAt(0) - b.charCodeAt(0)), Math.abs(Number(a[1]) - Number(b[1])))

/**
 * Pair departures with arrivals. Hinted moves are trusted (so promotions and
 * Hunger upgrades keep their mover); the rest pair same-colour, same-type pieces
 * by shortest distance (Reverse, Mimic). Unpaired departures fade out and
 * unpaired arrivals fade in.
 */
export function planAnimation(before: BoardPieces, after: BoardPieces, hints: readonly MoveHint[] = []): AnimationPlan {
  const changed = new Set([...Object.keys(before), ...Object.keys(after)].filter(square => before[square] !== after[square]))
  const departed = new Set([...changed].filter(square => before[square]))
  const arrived = new Set([...changed].filter(square => after[square]))
  const plan: AnimationPlan = { slides: [], fades: [], appears: [] }

  for (const hint of hints) {
    const piece = before[hint.from]
    if (!piece || !departed.has(hint.from)) continue
    departed.delete(hint.from)
    const landed = after[hint.to]
    const survived = !!landed && landed[0] === piece[0]
    if (survived) arrived.delete(hint.to)
    if (!hint.instant) plan.slides.push({ from: hint.from, to: hint.to, piece, fadeAtEnd: !survived })
    if (survived && landed !== piece) plan.appears.push(hint.to) // promotion or Hunger upgrade
  }

  const pairs = [...departed].flatMap(from => [...arrived].filter(to => after[to] === before[from]).map(to => ({ from, to, cost: distance(from, to) })))
    .sort((a, b) => a.cost - b.cost || a.from.localeCompare(b.from) || a.to.localeCompare(b.to))
  for (const { from, to } of pairs) {
    if (!departed.has(from) || !arrived.has(to)) continue
    departed.delete(from); arrived.delete(to)
    plan.slides.push({ from, to, piece: before[from], fadeAtEnd: false })
  }
  for (const square of [...departed].sort()) plan.fades.push({ square, piece: before[square] })
  plan.appears.push(...[...arrived].sort())
  return plan
}
