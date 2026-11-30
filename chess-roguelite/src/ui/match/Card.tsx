import type { CSSProperties } from 'react'
import type { ArtifactCard } from '../../game/artifacts'
type Props = { card: ArtifactCard; disabled: boolean; selected: boolean; onSelect: () => void; onLock: () => void; className?: string; slot?: number; style?: CSSProperties; note?: string }
export function Card({ card, disabled, selected, onSelect, onLock, className = '', slot, style, note }: Props) {
  const artifact = card.definition
  return <article data-hand-slot={slot} style={style} className={`artifact-card rarity-${artifact.rarity.toLowerCase()} ${selected ? 'card-selected' : ''} ${card.locked ? 'card-locked' : ''} ${card.pending ? 'card-pending' : ''} ${className}`} onContextMenu={event => { event.preventDefault(); onLock() }}>
    <button className="card-select" type="button" disabled={disabled} aria-pressed={selected} onClick={onSelect} aria-label={`${artifact.name}${note ? ` (${note})` : ''}, ${artifact.rarity}, ${artifact.type}`}>
      <span className="card-top"><span className="card-type">{artifact.type} artifact</span><span className="rarity"><i />{artifact.rarity}</span></span>
      <span className="card-icon" aria-hidden="true">{artifact.visual.symbol}</span>
      <span className="card-name">{artifact.name}</span>{note && <span className="card-note">{note}</span>}<span className="card-description">{artifact.description}</span>
    </button>
    {!card.pending && <button type="button" className="card-lock" onClick={onLock} aria-pressed={!!card.locked} aria-label={`${card.locked ? 'Unlock' : 'Lock'} ${artifact.name}`} title="Right-click card to toggle lock">{card.locked ? '🔒 Locked' : 'Lock card'}</button>}
  </article>
}
