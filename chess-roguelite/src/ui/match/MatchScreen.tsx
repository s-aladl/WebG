import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { Color } from 'chess.js'
import { GameBoard, BOARD_ID } from '../board/GameBoard'
import { PlayerPanel } from './PlayerPanel'
import { MatchHeader } from './MatchHeader'
import { ResultDialog } from './ResultDialog'
import { BoardAnimator } from '../board/BoardAnimator'
import { LastMoveArrow } from '../board/LastMoveArrow'
import type { MoveHint } from '../board/boardAnimation'
import type { GameAction } from '../../game/state'
import type { ArtifactCard } from '../../game/artifacts'
import { playCardAction } from '../../game/actions'
import { visibleGameState, visibleHand } from '../../game/visibility'
import { reversePiece } from '../../game/artifactRules'
import type { GameState, Promotion } from '../../game/types'
import type { PlayerNames } from '../../session'

export type MatchStatus = { title: string; description: string; turn: Color; over: boolean; check: boolean; winner: Color | null; reason: string | null; continuation: boolean }

/** Status with player names, as shown in the header and result dialog. */
function describeStatus(status: MatchStatus, players: PlayerNames, resignedBy?: Color | null) {
  const title = status.over && status.winner ? `${players[status.winner]} wins` : status.title
  const description = status.reason === 'resignation' && resignedBy ? `${players[resignedBy]} resigned.`
    : !status.over && status.check ? `${players[status.turn]} is in check. Protect your king.` : status.description
  return { title, description }
}

type Props = {
  modeLabel: string
  players: PlayerNames
  /** The state to render: the full state locally, or a hydrated private view online. */
  state: GameState
  status: MatchStatus
  /** Whose private view is rendered. */
  viewer: Color
  /** Seats whose cards and resign button this screen operates. */
  controls: Record<Color, boolean>
  /** False while another party (the computer, the server) is deciding. */
  interactive: boolean
  /** Shown instead of "… to move" while someone else decides, e.g. "Computer is thinking…". */
  waiting?: string | null
  orientation?: 'white' | 'black'
  notice: { key: string; text: string } | null
  onClearNotice: () => void
  /** Applies or sends an action; false when it was refused and nothing changed. */
  dispatch: (action: GameAction) => boolean
  onMainMenu: () => void
  result: { onPlayAgain: () => void; onMenu: () => void; playAgainLabel?: string; playAgainDisabled?: boolean; note?: string }
  /** Extra line under the masthead (connection state online). */
  banner?: ReactNode
  /** In the game grid: under the board on desktop, below both hands on small screens. */
  footer?: ReactNode
}

export function MatchScreen({ modeLabel, players, state: gameState, status, viewer, controls, interactive, waiting, orientation, notice, onClearNotice, dispatch, onMainMenu, result, banner, footer }: Props) {
  const [session, setSession] = useState(0)
  const [placement, setPlacement] = useState<ArtifactCard | null>(null)
  const [resigningPlayer, setResigningPlayer] = useState<Color | null>(null)
  const endGameDialog = useRef<HTMLDialogElement>(null)
  const droppedMove = useRef<MoveHint | null>(null)
  const clearNotice = useRef(onClearNotice)
  useEffect(() => { clearNotice.current = onClearNotice })
  useEffect(() => {
    if (resigningPlayer) endGameDialog.current?.showModal()
    else endGameDialog.current?.close()
  }, [resigningPlayer])
  useEffect(() => {
    const cancel = (event: KeyboardEvent) => { if (event.key === 'Escape') { setPlacement(null); clearNotice.current() } }
    window.addEventListener('keydown', cancel)
    return () => window.removeEventListener('keydown', cancel)
  }, [])
  const { title, description } = describeStatus(status, players, gameState.resignedBy)
  const turn = gameState.chess.turn()
  const canAct = (player: Color) => controls[player] && interactive && !status.over && turn === player
  function lockCard(card: ArtifactCard) {
    if (!canAct(card.owner) || card.pending) return
    dispatch({ type: 'lock', player: card.owner, cardId: card.id })
  }
  function selectCard(card: ArtifactCard) {
    if (!canAct(card.owner)) return
    // A pending Reverse is activated from the hand: free, and the Artifact Phase continues.
    if (card.pending) {
      const square = Object.entries(gameState.artifacts.pieces).find(([, attached]) => attached?.id === card.id)?.[0]
      if (square) artifactAction({ type: 'reverse', square })
      return
    }
    const action = playCardAction(card)
    if (action) { artifactAction(action); return }
    setPlacement(card); onClearNotice()
  }
  function place(square: string) {
    if (!placement) return
    if (dispatch(playCardAction(placement, square)!)) setPlacement(null)
  }
  function artifactAction(action: GameAction) {
    if (!dispatch(action)) return
    setPlacement(null)
    setSession(s => s + 1)
  }
  function move(from: string, to: string, promotion?: Promotion) {
    if (!interactive || !controls[turn]) return false
    return dispatch({ type: 'move', from, to, promotion })
  }
  function confirmEndGame() {
    const player = resigningPlayer
    if (!player) return
    if (!dispatch({ type: 'resign', player })) return
    setPlacement(null); onClearNotice(); setSession(s => s + 1)
    setResigningPlayer(null)
  }
  const placing = (player: Color) => canAct(player) && gameState.phase === 'artifact'
  // Pending Reverse labels for the viewer's own hand. Readiness is predicted from the
  // viewer's visible effects only (like move hints), so it cannot reveal hidden ones.
  const pendingNotes = pendingReverseNotes(gameState, viewer)
  const panel = (player: Color) => <PlayerPanel player={player} name={players[player]} cards={visibleHand(gameState, player, viewer)} active={!status.over && status.turn === player} canPlace={placing(player)} selectedId={placement?.id} onSelect={selectCard} onLock={lockCard} over={status.over || !controls[player]} onEndGame={() => setResigningPlayer(player)} round={gameState.round.currentRound} hidden={viewer !== player} pendingNotes={pendingNotes} />
  return <main className="app-shell">
    <header className="masthead"><a className="brand" href="./"><span className="brand-mark">♞</span><span>CHESS</span></a><div className="game-navigation"><span className="mode-label"><i /> {modeLabel}</span><button className="menu-button" onClick={onMainMenu}>Main menu</button></div></header>
    {banner}
    <MatchHeader round={gameState.round} players={players} title={title} description={description} over={status.over} check={status.check} activity={waiting && !status.over ? waiting : null}>
      {/* No Skip: moving a piece skips the card. Skip only accepts a result an artifact could still avoid. */}
      {placing(turn) && status.continuation && <div className="accept-result-bar"><button className="skip-artifact" onClick={() => artifactAction({ type: 'skip' })}>Accept result <span aria-hidden="true">→</span></button></div>}
    </MatchHeader>
    <div className="game-layout">
      {panel('w')}
      <section className="game-center" aria-label="Chess game">
        {/* The animator is a sibling, so it survives GameBoard remounts (its key resets selection state). */}
        <div className="board-stage">
          <GameBoard key={`${session}:${placement?.id ?? 'chess'}`} state={gameState} onMove={move} placement={placement} onPlace={place} viewer={viewer} interactive={interactive && controls[turn]} droppedRef={droppedMove} orientation={orientation} status={status} />
          <LastMoveArrow boardId={BOARD_ID} from={gameState.lastMove?.from} to={gameState.lastMove?.to} />
          <BoardAnimator state={gameState} boardId={BOARD_ID} droppedRef={droppedMove} />
        </div>
        <div className="board-placement-feedback" aria-live="polite">
        {placement && <div className="placement-toolbar"><span>Place {placement.definition.name}: {placement.definition.id === 'clear' ? 'choose any piece to clear its effects' : placement.definition.id === 'rescue-flag' ? 'choose a square under one of your pieces' : placement.definition.id === 'hunger' ? 'choose your pawn, knight, bishop or rook' : placement.definition.id === 'mimic' ? 'choose your piece with a matching enemy on its mirrored rank' : placement.definition.id === 'bomb' ? 'choose any square except a king or queen' : placement.definition.id === 'gamble' ? 'choose your pawn, knight, bishop or rook' : placement.definition.id === 'stasis' ? 'choose an enemy piece (except king)' : placement.definition.type === 'Square' ? 'choose an empty square' : 'choose your piece (except king)'}</span><button onClick={() => { setPlacement(null); onClearNotice() }}>Cancel</button></div>}
        </div>
        {notice && <p key={notice.key} className="artifact-notice" role="status">{notice.text}</p>}
      </section>
      {panel('b')}
      {footer}
    </div>
    <ResultDialog open={status.over} title={title} description={result.note ? `${description} ${result.note}` : description} onPlayAgain={result.onPlayAgain} onMenu={result.onMenu} playAgainLabel={result.playAgainLabel} playAgainDisabled={result.playAgainDisabled} />
    <dialog ref={endGameDialog} className="end-game-dialog" aria-labelledby="end-game-title" aria-describedby="end-game-description" onCancel={() => setResigningPlayer(null)} onClose={() => setResigningPlayer(null)}>
      <div className="end-game-dialog-content">
        <h2 id="end-game-title">End game?</h2>
        <p id="end-game-description">{resigningPlayer && `${players[resigningPlayer]} will resign. ${players[resigningPlayer === 'w' ? 'b' : 'w']} wins the match.`}</p>
        <div className="end-game-dialog-actions"><button autoFocus className="dialog-cancel" onClick={() => setResigningPlayer(null)}>Cancel</button><button className="dialog-confirm" onClick={confirmEndGame}>End game</button></div>
      </div>
    </dialog>
  </main>
}

function pendingReverseNotes(state: GameState, viewer: Color): Record<string, { label: string; ready: boolean }> {
  const view = visibleGameState(state, viewer), notes: Record<string, { label: string; ready: boolean }> = {}
  for (const [square, attached] of Object.entries(view.artifacts.pieces)) {
    if (attached?.definition.id !== 'reverse' || !state.hands[viewer].some(card => card.id === attached.id && card.pending)) continue
    const thisTurn = attached.attachedAt >= state.completedMoves
    const ready = !thisTurn && state.chess.turn() === viewer && state.phase === 'artifact' && reversePiece(view, square) !== null
    notes[attached.id] = { label: `On ${square} · ${thisTurn ? 'next turn' : ready ? 'ready' : state.phase === 'artifact' && state.chess.turn() === viewer ? 'blocked' : 'this turn'}`, ready }
  }
  return notes
}
