import { useEffect, useMemo, useState } from 'react'
import type { Color } from 'chess.js'
import type { GameAction } from '../../game/state'
import { MatchScreen } from '../match/MatchScreen'
import { OnlineChat } from './OnlineChat'
import { GAME_MODES, inviteUrl } from '../../session'
import { hydrateView } from '../../online/protocol'
import type { RoomSnapshot } from '../../online/rooms'
import { followRoom, OnlineError, sendCommand, serverInfo, type ConnectionState, type OnlineTicket } from '../../online/client'
import '../setup/StartScreen.css'

type Props = { ticket: OnlineTicket; onMenu: () => void }
const other = (color: Color): Color => color === 'w' ? 'b' : 'w'
const ERRORS: Record<string, string> = {
  'not-your-turn': 'Wait for your turn.',
  'game-over': 'The game has ended.',
  'not-playing': 'The game is not in progress.',
  offline: 'Connection lost. Reconnecting…',
}

/** One player's seat in an online room: lobby until both join, then the match. */
export function OnlineGame({ ticket, onMenu }: Props) {
  const [snapshot, setSnapshot] = useState<RoomSnapshot | null>(null)
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<{ key: number; text: string } | null>(null)
  const [dismissed, setDismissed] = useState<number | null>(null)
  useEffect(() => followRoom(ticket, next => { setSnapshot(next); setSending(false) }, setConnection), [ticket])
  const view = snapshot?.view ?? null
  const state = useMemo(() => view && hydrateView(view), [view])

  function leave() { sendCommand(ticket, { type: 'leave' }).catch(() => {}); onMenu() }
  if (connection === 'gone') return <OnlineMessage title="Room closed." text="This room no longer exists. The server may have restarted." onMenu={onMenu} />
  if (!snapshot || !view || !state) return <Lobby ticket={ticket} snapshot={snapshot} connection={connection} onCancel={leave} />

  const seat = snapshot.seat, opponent = other(seat), players = snapshot.players
  const status = view.status
  const closed = snapshot.stage === 'closed'
  const online = connection === 'open'
  function dispatch(action: GameAction) {
    if (sending || !online || closed) return false
    setSending(true); setError(null)
    sendCommand(ticket, { type: 'action', action: action.type === 'resign' ? { type: 'resign' } : action })
      .then(() => setSending(false))
      .catch(failure => {
        setSending(false)
        const code = failure instanceof OnlineError ? failure.code : 'server'
        setError({ key: Date.now(), text: ERRORS[code] ?? (action.type === 'move' ? 'That move is unavailable.' : 'That action is unavailable.') })
      })
    return true
  }
  function mainMenu() {
    if (closed || status.over || window.confirm(`Leave this online game? ${players[opponent]} will be told you left.`)) leave()
  }
  const notice = error ? { key: `e${error.key}`, text: error.text }
    : snapshot.notice && snapshot.notice.id !== dismissed ? { key: `n${snapshot.notice.id}`, text: snapshot.notice.text } : null
  const banner = !online ? 'Connection lost. Reconnecting to the server…'
    : closed ? `${players[snapshot.leftBy ?? opponent]} left the room.`
    : !snapshot.opponentConnected ? `${players[opponent]} is offline. The game continues when they reconnect.` : null
  const rematch = snapshot.rematch
  return <MatchScreen key={snapshot.game} modeLabel={`${GAME_MODES.online.label.toUpperCase()} · ROOM ${snapshot.code}`} players={players} state={state} status={status} viewer={seat}
    controls={{ w: seat === 'w', b: seat === 'b' }} interactive={online && !closed && !sending}
    waiting={status.turn !== seat ? `Waiting for ${players[opponent]}…` : null} orientation={seat === 'b' ? 'black' : 'white'}
    notice={notice} onClearNotice={() => { setError(null); setDismissed(snapshot.notice?.id ?? null) }} dispatch={dispatch} onMainMenu={mainMenu}
    banner={banner && <p className="online-banner" role="status">{banner}</p>}
    footer={<OnlineChat messages={snapshot.chat} opponent={players[opponent]}
      disabledReason={!online ? 'Reconnecting…' : closed ? `${players[opponent]} left the room` : null}
      onSend={text => sendCommand(ticket, { type: 'chat', text }).then(() => {})} />}
    result={{
      onMenu: leave,
      onPlayAgain: () => { sendCommand(ticket, { type: 'rematch' }).catch(() => setError({ key: Date.now(), text: 'Could not request a rematch.' })) },
      playAgainLabel: rematch.you ? 'Rematch requested' : rematch.opponent ? 'Accept rematch' : 'Rematch',
      playAgainDisabled: rematch.you || closed || !online,
      note: closed ? `${players[opponent]} left the room.` : rematch.you ? `Waiting for ${players[opponent]} to accept. Colours swap.` : rematch.opponent ? `${players[opponent]} wants a rematch. Colours swap.` : undefined,
    }} />
}

function Lobby({ ticket, snapshot, connection, onCancel }: { ticket: OnlineTicket; snapshot: RoomSnapshot | null; connection: ConnectionState; onCancel: () => void }) {
  const [copied, setCopied] = useState<'code' | 'link' | null>(null)
  const [server, setServer] = useState<{ publicUrl: string | null; addresses: string[] } | null>(null)
  useEffect(() => { serverInfo().then(setServer, () => {}) }, [])
  const origin = typeof location !== 'undefined' ? location.origin : ''
  const local = typeof location !== 'undefined' && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
  const port = typeof location !== 'undefined' && location.port ? `:${location.port}` : ''
  // Where a friend can reach this server: the deployed URL; at home, a LAN address
  // rather than "localhost" (which would point at the friend's own device).
  const lan = local && !server?.publicUrl ? server?.addresses[0] : undefined
  const base = server?.publicUrl ?? (lan ? `http://${lan}${port}` : origin)
  const link = inviteUrl(base, ticket.code)
  const shareable = typeof navigator !== 'undefined' && typeof navigator.share === 'function'
  async function copy(kind: 'code' | 'link') {
    try { await navigator.clipboard.writeText(kind === 'code' ? ticket.code : link); setCopied(kind) } catch { setCopied(null) }
  }
  async function share() {
    try { await navigator.share({ title: 'Play CHESS with me', text: `Join my CHESS game with code ${ticket.code}`, url: link }) } catch { /* dismissed */ }
  }
  return <main className="start-screen">
    <div className="start-brand" aria-hidden="true">♞</div>
    <p className="eyebrow">CHESS</p>
    <h1 id="start-title">Play online.</h1>
    <section className="match-setup online-setup" aria-labelledby="start-title">
      <div className="setup-mode"><span aria-hidden="true">{GAME_MODES.online.icon}</span><h2>{GAME_MODES.online.label}</h2></div>
      <p className="online-lead">{snapshot ? `Send your opponent this invite link or code, ${snapshot.players[snapshot.seat]}.` : 'Connecting to the room…'}</p>
      <div className="room-code-row">
        <output className="room-code" aria-label={`Room code ${[...ticket.code].join(' ')}`}>{ticket.code}</output>
        <button type="button" className="room-copy" onClick={() => copy('code')}>{copied === 'code' ? 'Copied' : 'Copy code'}</button>
      </div>
      <div className="invite-row">
        <output className="online-address invite-link" aria-label="Invite link">{link}</output>
        <div className="invite-actions">
          <button type="button" className="room-copy" onClick={() => copy('link')}>{copied === 'link' ? 'Copied' : 'Copy link'}</button>
          {shareable && <button type="button" className="room-copy" onClick={share}>Share</button>}
        </div>
      </div>
      <p className="online-status" role="status"><span className="online-pulse" aria-hidden="true" />{connection === 'open' && snapshot ? 'Waiting for an opponent to join…' : connection === 'reconnecting' ? 'Reconnecting to the server…' : 'Connecting…'}</p>
      {local && !server?.publicUrl && <p className="setup-note">{lan ? 'This link works for devices on the same Wi-Fi. To play over the internet, deploy the server to a public HTTPS address.' : 'This server is only reachable from this computer. Use a local network address or deploy it to play with others.'}</p>}
      <div className="setup-actions"><button className="setup-back" type="button" onClick={onCancel}><span aria-hidden="true">←</span> Cancel room</button></div>
    </section>
  </main>
}

function OnlineMessage({ title, text, onMenu }: { title: string; text: string; onMenu: () => void }) {
  return <main className="start-screen">
    <div className="start-brand" aria-hidden="true">♞</div>
    <p className="eyebrow">CHESS</p>
    <h1 id="start-title">{title}</h1>
    <section className="match-setup online-setup" aria-labelledby="start-title">
      <p className="online-lead">{text}</p>
      <div className="setup-actions"><button className="setup-back" type="button" onClick={onMenu}><span aria-hidden="true">←</span> Main menu</button></div>
    </section>
  </main>
}
