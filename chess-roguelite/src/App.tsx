import { useState, useEffect, useRef } from 'react'
import { LocalTurnGate } from './ui/match/TurnHandoff'
import type { Color } from 'chess.js'
import { createGameState, dispatchGame, gameStatus } from './game/state'
import type { GameAction } from './game/state'
import { visibleActionMessages } from './game/visibility'
import { StartScreen } from './ui/setup/StartScreen'
import { MatchScreen } from './ui/match/MatchScreen'
import { OnlineGame } from './ui/online/OnlineGame'
import { GAME_MODES, roomCodeFromSearch, type MatchSetup } from './session'
import { loadTicket, saveTicket, type OnlineTicket } from './online/client'
import { createComputerChooser } from './ai/computer/client'
import { decideComputerAction } from './ai/computer/turn'
import './ui/match/match.css'
// In Computer mode the human plays White and the AI plays Black.
const COMPUTER_COLOUR: Color = 'b'
// Brief pause so each computer action is visible before the next one.
const COMPUTER_DELAY_MS = 450
function App() {
  const [match, setMatch] = useState<MatchSetup | null>(null)
  const [rematch, setRematch] = useState<MatchSetup | null>(null)
  // An online room in this tab survives a refresh: rejoin it instead of the menu.
  const [online, setOnline] = useState<OnlineTicket | null>(loadTicket)
  // An invite link (?room=CODE) opens the join screen once; the address bar is then cleaned.
  const [invite] = useState(() => typeof location === 'undefined' ? null : roomCodeFromSearch(location.search))
  useEffect(() => { if (invite) history.replaceState(null, '', location.pathname) }, [invite])
  function mainMenu() { setMatch(null); setRematch(null); setOnline(null); saveTicket(null) }
  if (online) return <OnlineGame ticket={online} onMenu={mainMenu} />
  return match
    ? <GameSession setup={match} onMenu={mainMenu} onPlayAgain={() => { setRematch(match); setMatch(null) }} />
    : <StartScreen initialSetup={rematch} invite={invite} onStart={setup => { setMatch(setup); setRematch(null) }} onOnline={ticket => { saveTicket(ticket); setOnline(ticket) }} />
}
function GameSession({ setup: { mode, players }, onMenu, onPlayAgain }: { setup: MatchSetup; onMenu: () => void; onPlayAgain: () => void }) {
  const [gameState, setGameState] = useState(createGameState)
  const [acknowledgedTurn, setAcknowledgedTurn] = useState(0)
  const [notice, setNotice] = useState('')
  const [noticeOwner, setNoticeOwner] = useState<Color>('w')
  const computer: Color | null = mode === 'computer' ? COMPUTER_COLOUR : null
  // Whose private view is rendered: the human in Computer mode, else the active player.
  const viewer: Color = computer ? (computer === 'w' ? 'b' : 'w') : gameState.chess.turn()
  const chooser = useRef<ReturnType<typeof createComputerChooser> | null>(null)
  useEffect(() => {
    if (!computer) return
    const created = createComputerChooser()
    chooser.current = created
    return () => { created.dispose(); if (chooser.current === created) chooser.current = null }
  }, [computer])
  function dispatch(action: GameAction) {
    const result = dispatchGame(gameState, action)
    if (result.error) {
      setNoticeOwner(gameState.chess.turn())
      setNotice(action.type === 'move' ? 'That move is unavailable.' : 'That action is unavailable.')
      return false
    }
    setGameState(result.state)
    if (action.type === 'lock') return true
    // Local play shows move outcomes to the next player; Computer mode always to the human.
    // Artifact outcomes go to the player who acted.
    const recipient = action.type === 'move' ? (computer ? viewer : result.state.chess.turn()) : gameState.chess.turn()
    setNoticeOwner(recipient)
    setNotice(action.type === 'skip' || action.type === 'resign' ? '' : visibleActionMessages(gameState, result.state, recipient))
    return true
  }
  const status = gameStatus(gameState)
  const computerTurn = !!computer && !status.over && status.turn === computer
  useEffect(() => {
    if (!computer || gameStatus(gameState).over || gameState.chess.turn() !== computer) return
    let cancelled = false
    const timer = setTimeout(async () => {
      const choose = chooser.current?.choose
      if (!choose) return
      const action = await decideComputerAction(gameState, computer, choose)
      if (cancelled || !action) return
      const result = dispatchGame(gameState, action)
      if (result.error) return
      setNoticeOwner(viewer)
      setNotice(visibleActionMessages(gameState, result.state, viewer))
      setGameState(result.state)
    }, COMPUTER_DELAY_MS)
    return () => { cancelled = true; clearTimeout(timer) }
  }, [gameState, computer, viewer])
  function returnToMenu() {
    if (!gameState.previous || window.confirm('Return to the menu? This game will be cleared.')) onMenu()
  }
  return <LocalTurnGate mode={mode} completedTurns={gameState.completedMoves} acknowledgedTurn={acknowledgedTurn} over={status.over} player={status.turn} name={players[status.turn]} onStart={() => setAcknowledgedTurn(gameState.completedMoves)}>
    <MatchScreen modeLabel={GAME_MODES[mode].label.toUpperCase()} players={players} state={gameState} status={status} viewer={viewer}
      controls={{ w: computer !== 'w', b: computer !== 'b' }} interactive={!computerTurn} waiting={computerTurn ? `${players[status.turn]} is thinking…` : null}
      notice={notice && noticeOwner === viewer ? { key: `${gameState.actionLog.length}:${notice}`, text: notice } : null} onClearNotice={() => setNotice('')}
      dispatch={dispatch} onMainMenu={returnToMenu} result={{ onPlayAgain, onMenu }} />
  </LocalTurnGate>
}
export default App
