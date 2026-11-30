import type { ReactNode } from 'react'
import type { RoundState } from '../../game/state'
import type { PlayerNames } from '../../session'
import { MOVES_PER_ROUND } from '../../game/rounds'

type CountdownProps = {
  round: RoundState
  players: PlayerNames
  activity?: string | null
}

type Props = CountdownProps & {
  title: string
  description: string
  over: boolean
  check: boolean
  children?: ReactNode
}

export function MatchHeader({ round, players, title, description, over, check, activity, children }: Props) {
  return <section className="match-header" aria-label="Match information and turn actions">
    <div className="match-overview">
      {(['w', 'b'] as const).map(player => <div key={player} className={`match-player match-player-${player} ${!over && round.currentPlayer === player ? 'match-player-active' : ''}`}>
        <span className={`player-avatar ${player === 'w' ? 'white-avatar' : 'black-avatar'}`} aria-hidden="true">{player === 'w' ? '♔' : '♚'}</span>
        <div className="match-player-details">
          <h2 className="match-player-name" title={players[player]}>{players[player]}</h2>
          <p><span className="player-colour">{player === 'w' ? 'White' : 'Black'}</span><strong>{round.movesRemaining[player]}</strong> moves remaining</p>
        </div>
      </div>)}
      <div className="match-round">
        <RefreshCountdown round={round} players={players} activity={activity} />
        <div className="match-status" role="status">
          <strong>{over ? title : check ? 'Check' : ''}</strong>
          {(over || check) && <p>{description}</p>}
        </div>
      </div>
    </div>
    {children}
  </section>
}

// Countdown to the next card refresh: one ball per turn of the round (six, three per
// player), with a down arrow over the ball for the turn being played now.
function RefreshCountdown({ round, players, activity }: CountdownProps) {
  return <section className="round-indicator refresh-countdown" aria-label="Card refresh countdown" aria-live="polite" aria-atomic="true">
    <ol className="refresh-pips" aria-label={`${MOVES_PER_ROUND - round.movesWithinRound} of ${MOVES_PER_ROUND} turns until new cards`}>
      {Array.from({ length: MOVES_PER_ROUND }, (_, index) => {
        const colour = index % 2 === 0 ? 'w' : 'b' // every round opens with White
        const stage = index < round.movesWithinRound ? 'done' : index === round.movesWithinRound ? 'current' : 'upcoming'
        return <li key={index} className={`refresh-pip pip-${colour} pip-${stage}`} aria-current={stage === 'current' ? 'step' : undefined} />
      })}
    </ol>
    <p className="current-turn"><i className={round.currentPlayer === 'w' ? 'white-dot' : 'black-dot'} /><span className="current-player-name">{activity ?? `${players[round.currentPlayer]} to move`}</span></p>
  </section>
}
