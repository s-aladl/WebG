import { useState, type FormEvent } from 'react'
import { GAME_MODES, isRoomCode, MAX_NAME_LENGTH, normalizeRoomCode, ROOM_CODE_LENGTH } from '../../session'
import { hostRoom, joinRoom, OnlineError, type OnlineTicket } from '../../online/client'

// Online setup: enter a name, then host a room (the server issues the code) or join
// one by code. An invite link supplies the code, so joining is one tap after the name.
// Once the server accepts, `onConnected` hands over to OnlineGame.
type Stage = 'choose' | 'join'
type Props = { initialName?: string; onBack: () => void; onConnected?: (ticket: OnlineTicket) => void; inviteCode?: string | null }

export function OnlineSetup({ initialName = '', onBack, onConnected, inviteCode = null }: Props) {
  const [name, setName] = useState(initialName)
  const [stage, setStage] = useState<Stage>('choose')
  const [code, setCode] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const playerName = name.trim().replace(/\s+/g, ' ')

  async function connect(request: () => Promise<OnlineTicket>) {
    setBusy(true); setError('')
    try { onConnected?.(await request()) } catch (failure) {
      setError(failure instanceof OnlineError ? failure.message : 'Something went wrong. Please try again.')
      setBusy(false)
    }
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (stage === 'join' && isRoomCode(code) && !busy) connect(() => joinRoom(code, playerName))
  }
  const back = () => { setError(''); setStage('choose') }

  return <form className="match-setup online-setup" aria-labelledby="start-title" onSubmit={submit} aria-busy={busy}>
    <div className="setup-mode"><span aria-hidden="true">{GAME_MODES.online.icon}</span><h2>{GAME_MODES.online.label}</h2></div>

    {stage === 'choose' && <>
      <div className="setup-player">
        <label htmlFor="online-player-name">Your name</label>
        <input id="online-player-name" type="text" value={name} placeholder="Enter your name" maxLength={MAX_NAME_LENGTH}
          autoComplete="off" spellCheck={false} autoFocus onChange={event => setName(event.target.value)} />
      </div>
      <div className="online-choices" role="group" aria-label="Online room options">
        <button type="button" className="online-choice" disabled={!playerName || busy} onClick={() => connect(() => hostRoom(playerName))}>
          <span className="online-choice-icon" aria-hidden="true">⌂</span><strong>Host a room</strong><span>Create a code to share with a friend.</span>
        </button>
        {inviteCode
          ? <button type="button" className="online-choice online-choice-invite" disabled={!playerName || busy} onClick={() => connect(() => joinRoom(inviteCode, playerName))}>
            <span className="online-choice-icon" aria-hidden="true">⇥</span><strong>Join room {inviteCode}</strong><span>You were invited to this room.</span>
          </button>
          : <button type="button" className="online-choice" disabled={!playerName || busy} onClick={() => { setCode(''); setError(''); setStage('join') }}>
            <span className="online-choice-icon" aria-hidden="true">⇥</span><strong>Join a room</strong><span>Enter the code your friend shared.</span>
          </button>}
      </div>
      {!playerName && <p className="setup-note">Enter your name to host or join a room.</p>}
      {busy && <p className="online-status" role="status"><span className="online-pulse" aria-hidden="true" />Connecting…</p>}
      {error && <p className="online-error" role="alert">{error}</p>}
      <div className="setup-actions"><button className="setup-back" type="button" onClick={onBack}><span aria-hidden="true">←</span> Game modes</button></div>
    </>}

    {stage === 'join' && <>
      <div className="setup-player">
        <label htmlFor="room-code-input">Room code</label>
        <input id="room-code-input" className="room-code-input" type="text" inputMode="text" value={code} placeholder="e.g. K7MP2Q"
          maxLength={ROOM_CODE_LENGTH + 4} autoComplete="off" autoCapitalize="characters" spellCheck={false} autoFocus
          aria-describedby="room-code-help" onChange={event => { setCode(normalizeRoomCode(event.target.value)); setError('') }} />
        <p id="room-code-help" className="setup-note">{ROOM_CODE_LENGTH} letters or numbers, as shown on your friend's screen. Joining as {playerName}.</p>
      </div>
      {busy && <p className="online-status" role="status"><span className="online-pulse" aria-hidden="true" />Joining the room…</p>}
      {error && <p className="online-error" role="alert">{error}</p>}
      <div className="setup-actions">
        <button className="setup-back" type="button" onClick={back}><span aria-hidden="true">←</span> Back</button>
        <button className="setup-start" type="submit" disabled={!isRoomCode(code) || busy}>Join room <span aria-hidden="true">↗</span></button>
      </div>
    </>}
  </form>
}
