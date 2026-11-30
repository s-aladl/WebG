import { useState, type FormEvent } from 'react'
import { createMatchSetup, defaultPlayerNames, GAME_MODES, MAX_NAME_LENGTH, type GameMode, type MatchSetup, type PlayerNames } from '../../session'
import { OnlineSetup } from '../online/OnlineSetup'
import type { OnlineTicket } from '../../online/client'
import './StartScreen.css'

type Props = { initialSetup?: MatchSetup | null; invite?: string | null; onStart: (setup: MatchSetup) => void; onOnline?: (ticket: OnlineTicket) => void }

export function StartScreen({ initialSetup, invite, onStart, onOnline }: Props) {
  const [mode, setMode] = useState<GameMode | null>(invite ? 'online' : initialSetup?.mode ?? null)
  const [names, setNames] = useState<PlayerNames>(initialSetup?.players ?? { w: '', b: '' })
  function startGame(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (mode) onStart(createMatchSetup(mode, names))
  }
  return <main className="start-screen">
    <div className="start-brand" aria-hidden="true">♞</div>
    <p className="eyebrow">CHESS</p>
    <h1 id="start-title">{mode === 'online' ? 'Play online.' : mode ? 'Name your players.' : 'Choose your game.'}</h1>
    {mode === 'online' ? <OnlineSetup initialName={initialSetup?.players.w ?? ''} onBack={() => setMode(null)} onConnected={onOnline} inviteCode={invite} /> : mode ? <form className="match-setup" aria-labelledby="start-title" onSubmit={startGame}>
      <div className="setup-mode"><span aria-hidden="true">{GAME_MODES[mode].icon}</span><h2>{GAME_MODES[mode].label}</h2></div>
      <div className="setup-players">
        {(['w', 'b'] as const).map(player => <div className="setup-player" key={player}>
          <label htmlFor={`player-name-${player}`}><i className={player === 'w' ? 'white-dot' : 'black-dot'} aria-hidden="true" />{mode === 'computer' ? player === 'w' ? 'You (White)' : 'Computer (Black)' : `${player === 'w' ? 'White' : 'Black'} player`}</label>
          <input id={`player-name-${player}`} name={`player-name-${player}`} type="text" value={names[player]} placeholder={defaultPlayerNames(mode)[player]} maxLength={MAX_NAME_LENGTH} autoComplete="off" spellCheck={false} autoFocus={player === 'w'} onChange={event => setNames(current => ({ ...current, [player]: event.target.value }))} />
        </div>)}
      </div>
      <div className="setup-actions"><button className="setup-back" type="button" onClick={() => setMode(null)}><span aria-hidden="true">←</span> Game modes</button><button className="setup-start" type="submit">Start game <span aria-hidden="true">↗</span></button></div>
    </form> : <div className="mode-options">
      {(Object.keys(GAME_MODES) as GameMode[]).map(option => <button className="mode-option" key={option} onClick={() => setMode(option)}>
        <span className="mode-icon-row"><span className="mode-icon" aria-hidden="true">{GAME_MODES[option].icon}</span></span>
        <span className="mode-title">{GAME_MODES[option].label}</span>
        <span className="mode-description">{GAME_MODES[option].description}</span>
        <span className="mode-action">Choose {GAME_MODES[option].label.toLowerCase()} <span aria-hidden="true">↗</span></span>
      </button>)}
    </div>}
  </main>
}
