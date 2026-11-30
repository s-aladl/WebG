import type { Color } from 'chess.js'
import type { ReactNode } from 'react'
import type { GameMode } from '../../session'
import './TurnHandoff.css'

type Props = { player: Color; name: string; onStart: () => void }

export function TurnHandoff({ player, name, onStart }: Props) {
  return <main className="turn-handoff" role="dialog" aria-modal="true" aria-labelledby="handoff-title" aria-describedby="handoff-description" onKeyDown={event => {
    if (event.key === 'Escape' || event.key === 'Tab') {
      event.preventDefault()
      event.stopPropagation()
      if (event.key === 'Tab') event.currentTarget.querySelector('button')?.focus()
    }
  }}>
    <section className="turn-handoff-card">
      <span className={`handoff-avatar ${player === 'w' ? 'white-avatar' : 'black-avatar'}`} aria-hidden="true">{player === 'w' ? '♔' : '♚'}</span>
      <p className="eyebrow">{player === 'w' ? 'White' : 'Black'} to play</p>
      <h1 id="handoff-title">Pass the phone to <span>{name}</span></h1>
      <p id="handoff-description">Their cards stay hidden until they start their turn.</p>
      <button autoFocus className="handoff-start" onClick={onStart} aria-label={`Start ${name}’s turn`}>Start turn <span aria-hidden="true">→</span></button>
    </section>
  </main>
}

type GateProps = Props & { mode: GameMode; completedTurns: number; acknowledgedTurn: number; over: boolean; children: ReactNode }

export function LocalTurnGate({ mode, completedTurns, acknowledgedTurn, over, children, ...handoff }: GateProps) {
  // Decide in the same render as the move, never in an effect after paint.
  // Incoming hands, board effects and controls do not mount until acknowledged.
  if (mode === 'local' && !over && completedTurns !== acknowledgedTurn) return <TurnHandoff {...handoff} />
  return children
}
