import { useState, type CSSProperties } from 'react'
import { Chessboard } from 'react-chessboard'
import type { Color, Square } from 'chess.js'
import type { Promotion } from '../../game/types'
import { gameStatus, MOVES_PER_ROUND, type GameState } from '../../game/state'
import type { ArtifactCard } from '../../game/artifacts'
import { placementError, candidateMoves } from '../../game/artifactRules'
import { visibleGameState } from '../../game/visibility'
import type { MoveHint } from './boardAnimation'
import type { PlacedArtifact } from '../../game/types'

/** DOM id prefix of the board; BoardAnimator locates squares with it. */
export const BOARD_ID = 'local-chess'
// `viewer` fixes whose private effects are shown (the human in Computer mode);
// `interactive` is false while the computer is choosing.
// `status` overrides the board's own reading of check/game over: online, `state` is only
// the player's visible world, so the server's status is authoritative.
type Props = { state: GameState; placement: ArtifactCard | null; onPlace: (square: string) => void; onMove: (from: string, to: string, promotion?: Promotion) => boolean; viewer?: Color; interactive?: boolean; droppedRef?: { current: MoveHint | null }; orientation?: 'white' | 'black'; status?: { over: boolean; check: boolean } }
export function GameBoard({ state, onMove, placement, onPlace, viewer, interactive = true, droppedRef, orientation = 'white', status: shownStatus }: Props) {
  const view = visibleGameState(state, viewer ?? state.chess.turn())
  const game = state.chess, artifacts = view.artifacts
  const status = shownStatus ?? gameStatus(state)
  const over = status.over
  const [selected, setSelected] = useState<string | null>(null)
  const [pending, setPending] = useState<{ from: string; to: string } | null>(null)
  const styles: Record<string, CSSProperties> = {}
  const validTargets = new Set<string>()
  // The previous chess move is drawn by LastMoveArrow (a dotted overlay), not tinted squares.
  if (selected) styles[selected] = { backgroundColor: '#d5bb65' }
  // A move is allowed in either phase: during the Artifact Phase it skips the card.
  for (const move of selected ? candidateMoves(view, selected) : []) styles[move.to] = { backgroundImage: game.get(move.to) ? 'radial-gradient(transparent 56%, #294a4977 57%, #294a4977 69%, transparent 70%)' : 'radial-gradient(#294a4977 23%, transparent 25%)' }
  if (status.check) {
    const king = game.board().flat().find(p => p?.type === 'k' && p.color === game.turn())
    if (king) styles[king.square] = { backgroundColor: '#cf7167' }
  }
  if (placement) {
    for (const file of 'abcdefgh') for (const rank of '12345678') {
      const square = `${file}${rank}`
      if (!placementError(view, placement, square)) validTargets.add(square)
    }
  }
  function attempt(from: string, to: string, dragged = false) {
    if (pending || placement) return false
    const candidates = candidateMoves(view, from).filter(move => move.to === to)
    if (!candidates.length) return false
    if (candidates.some(move => move.promotion)) { setPending({ from, to }); setSelected(from); return false }
    // A dragged piece is already on its square, so the animator must not slide it.
    if (droppedRef) droppedRef.current = dragged ? { from, to } : null
    const accepted = onMove(from, to)
    if (!accepted && droppedRef) droppedRef.current = null
    if (accepted) setSelected(null)
    return accepted
  }
  return <div className="board-frame">
    <Chessboard options={{ id: BOARD_ID, position: game.fen(), boardOrientation: orientation, showAnimations: false, squareStyles: styles,
      squareRenderer: ({ square, children }) => <div className={`artifact-square ${view.frozen[square as Square] ? 'frozen-square' : ''} ${view.stasis[square as Square] ? 'stasis-square' : ''} ${view.mimics.some(link => link.a === square || link.b === square) ? 'mimic-square' : ''} ${placement ? validTargets.has(square) ? 'artifact-target-valid' : 'artifact-target-muted' : ''}`} style={placement ? undefined : styles[square]}>{children}{validTargets.has(square) && <span className="artifact-target-marker" aria-hidden="true"><i /><i /><i /><i />{placement?.definition.type === 'Square' && <b>＋</b>}</span>}{(['tiles', 'pieces'] as const).map(category => {
        const card = artifacts[category][square as Square]
        return card && <ArtifactMark key={card.id} card={card} category={category} occupied={!!game.get(square as Square)} round={state.round.currentRound} fuse={MOVES_PER_ROUND - state.round.movesWithinRound} />
      })}{view.mimics.filter(link => link.a === square || link.b === square).map(link => <span key={link.id} className="mimic-badge" title={`Mimic linked to ${link.a === square ? link.b : link.a} until Round ${state.round.currentRound + 1}`}>⇅ R{state.round.currentRound}</span>)}{view.stasis[square as Square] && <span className="frozen-badge" title="Stasis: blocked for the next enemy turn">⏸ 1 turn</span>}{view.frozen[square as Square] && <span className="frozen-badge" title={`Frozen until Round ${state.round.currentRound + 1}`}>❄ R{state.round.currentRound}</span>}</div>,
      darkSquareStyle: { backgroundColor: '#6b8b7b' }, lightSquareStyle: { backgroundColor: '#eeecdf' },
      allowDrawingArrows: false, allowDragging: interactive && !pending && !placement && !over,
      canDragPiece: ({ piece }) => interactive && piece.pieceType[0] === game.turn(),
      onPieceDrag: ({ square }) => setSelected(square),
      onPieceDrop: ({ sourceSquare, targetSquare }) => targetSquare ? attempt(sourceSquare, targetSquare, true) : false,
      onSquareClick: ({ square }) => {
        if (pending || over || !interactive) return
        if (placement) { onPlace(square); return }
        if (selected && attempt(selected, square)) return
        const piece = game.get(square as Square)
        setSelected(piece?.color === game.turn() && square !== selected ? square : null)
      },
    }} />
    {pending && <div className="promotion-overlay"><section className="promotion-dialog" role="dialog" aria-modal="true" aria-labelledby="promotion-title"><p className="eyebrow">FINAL RANK</p><h2 id="promotion-title">Choose your promotion</h2><div className="promotion-options">{(['q','r','b','n'] as const).map((piece, i) => <button autoFocus={i === 0} key={piece} onClick={() => { onMove(pending.from, pending.to, piece); setPending(null); setSelected(null) }}>{(game.turn() === 'w' ? ['♕','♖','♗','♘'] : ['♛','♜','♝','♞'])[i]}<span>{['Queen','Rook','Bishop','Knight'][i]}</span></button>)}</div><button className="cancel" onClick={() => { setPending(null); setSelected(null) }}>Cancel</button></section></div>}
  </div>
}















// Your own artifacts on the board: tile cards enchant the whole square behind the
// piece; piece cards are a medallion worn on the piece. Each artifact has its own colour.
// `fuse`: completed turns left before round-end effects (Bomb detonation, Wall/Phase expiry).
function ArtifactMark({ card, category, occupied, round, fuse }: { card: PlacedArtifact; category: 'tiles' | 'pieces'; occupied: boolean; round: number; fuse: number }) {
  const { id, name, description, visual } = card.definition
  const status = id === 'rescue-flag' ? (!card.armed ? '○' : occupied ? 'Ⅱ' : '✓')
    : id === 'wall' || id === 'phase' ? `R${round}` : null // Bomb shows its fuse on the icon
  const detail = id === 'rescue-flag' ? (!card.armed ? ' Waiting for departure.' : occupied ? ' Paused while occupied.' : ' Armed for rescue.')
    : id === 'bomb' ? ` Detonates in ${fuse} turn${fuse === 1 ? '' : 's'}.` : ''
  const label = `${card.owner === 'w' ? 'White' : 'Black'}: ${name}. ${description}${detail}`
  const urgency = id === 'bomb' && fuse <= 2 ? 'mark-imminent' : id === 'rescue-flag' && card.armed ? 'mark-armed' : ''
  const classes = `${category === 'tiles' ? 'board-tile' : 'board-charm'} mark-${id} owner-${card.owner} ${urgency} ${occupied ? 'tile-occupied' : ''}`
  return <span className={classes} title={label} aria-label={name}>
    {id === 'bomb' ? <BombIcon fuse={fuse} /> : id === 'mine' ? <MineIcon /> : category === 'tiles' ? <span className="board-tile-glyph" aria-hidden="true">{visual.symbol}</span> : visual.symbol}
    {status && <small className="board-status">{status}</small>}
  </span>
}

// A lit bomb with its fuse count: completed turns until it detonates at round end.
function BombIcon({ fuse }: { fuse: number }) {
  return <svg className="bomb-icon" viewBox="0 0 64 64" aria-hidden="true">
    <path d="M39 20 C 44 12, 50 13, 53 7" fill="none" stroke="#d8b878" strokeWidth="3.2" strokeLinecap="round" />
    <circle className="bomb-spark" cx="53" cy="7" r="4.5" />
    <rect x="33" y="16" width="11" height="9" rx="2" transform="rotate(35 38.5 20.5)" fill="#454b55" stroke="#1a1d22" strokeWidth="1.5" />
    <circle cx="29" cy="38" r="21" fill="#1d2127" stroke="#0b0c0e" strokeWidth="2" />
    <ellipse cx="21" cy="29" rx="7" ry="5" fill="#ffffff30" transform="rotate(-30 21 29)" />
    <text x="29" y="45.5" textAnchor="middle" className="bomb-count">{fuse}</text>
  </svg>
}

// A landmine: a plain steel dome on a base plate with a softly glowing trigger.
function MineIcon() {
  return <svg className="mine-icon" viewBox="0 0 64 64" aria-hidden="true">
    <ellipse cx="32" cy="44" rx="25" ry="8" fill="#2a2e28" stroke="#0d0f0c" strokeWidth="2" />
    <path d="M12 42 C 12 22, 52 22, 52 42 Z" fill="#4d5449" stroke="#141712" strokeWidth="2" />
    <path d="M18 36 C 20 28, 30 25, 37 27" fill="none" stroke="#ffffff33" strokeWidth="3" strokeLinecap="round" />
    <circle cx="32" cy="27" r="4.5" fill="#2b0d0b" stroke="#120807" strokeWidth="1.5" />
    <circle className="mine-trigger" cx="32" cy="27" r="3" />
  </svg>
}
