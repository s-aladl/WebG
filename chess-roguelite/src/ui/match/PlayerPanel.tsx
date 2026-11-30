import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import type { Color } from 'chess.js'
import type { ArtifactCard } from '../../game/artifacts'
import { Card } from './Card'

type Props = {
  player: Color; name: string; cards: readonly (ArtifactCard | null)[]; active: boolean; canPlace: boolean; selectedId?: string
  onSelect: (card: ArtifactCard) => void; onLock: (card: ArtifactCard) => void; onEndGame: () => void; over: boolean
  /** Changes when hands refresh; hidden placeholders cycle with it. */
  round: number
  /** Whether this hand is concealed from the viewer. Explicit: an empty hand reveals nothing either way. */
  hidden: boolean
  /** Pending Reverse cards: where they are attached and whether they can be used now. */
  pendingNotes?: Readonly<Record<string, { label: string; ready: boolean }>>
}

// Presentation-only hand motion. A used card leaves as an inert ghost that slides
// off towards the panel's outer edge; new cards slide in from that edge. Visible
// cards are tracked by instance. Hidden cards are tracked only by public facts
// (count and round), so an opponent's locked cards are indistinguishable.
const CARD_LEAVE_MS = 420
const CARD_ENTER_MS = 460
type Slot = { key: string; card: ArtifactCard | null }
type Ghost = Slot & { id: number; rect: { left: number; top: number; width: number; height: number } }
let ghostIds = 0

function useHandMotion(slots: Slot[], hidden: boolean) {
  const hand = useRef<HTMLDivElement>(null)
  const rects = useRef(new Map<string, Ghost['rect']>())
  const previous = useRef<{ slots: Slot[]; hidden: boolean } | null>(null)
  const timers = useRef<number[]>([])
  const [ghosts, setGhosts] = useState<Ghost[]>([])
  const [entering, setEntering] = useState<ReadonlyMap<string, number>>(new Map())
  const signature = `${hidden}|${slots.map(slot => slot.key).join('|')}`

  useLayoutEffect(() => {
    const before = previous.current
    previous.current = { slots, hidden }
    // Hand visibility flipped (Local turn change): new baseline, no motion.
    if (!before || before.hidden !== hidden) return
    const now = new Set(slots.map(slot => slot.key)), was = new Set(before.slots.map(slot => slot.key))
    const leaving = before.slots.filter(slot => !now.has(slot.key) && rects.current.has(slot.key))
      .map(slot => ({ ...slot, id: ++ghostIds, rect: rects.current.get(slot.key)! }))
    const arriving = slots.filter(slot => !was.has(slot.key)).map(slot => slot.key)
    if (leaving.length) {
      setGhosts(current => [...current, ...leaving])
      timers.current.push(window.setTimeout(() => setGhosts(current => current.filter(ghost => !leaving.includes(ghost))), CARD_LEAVE_MS))
    }
    // Cards that stay glide from their old slot to their new one (FLIP), a beat
    // after the used card starts leaving, instead of jumping under it.
    if (leaving.length && hand.current && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      slots.forEach((slot, index) => {
        const old = rects.current.get(slot.key)
        const node = hand.current!.querySelector<HTMLElement>(`:scope > [data-hand-slot="${index}"]`)
        if (!old || !node || old.top === node.offsetTop) return
        node.animate([{ transform: `translateY(${old.top - node.offsetTop}px)` }, { transform: 'none' }],
          { duration: 340, delay: 140, easing: 'cubic-bezier(.3,.8,.3,1)', fill: 'backwards' })
      })
    }
    if (arriving.length) {
      // New cards follow outgoing ones, staggered slightly top to bottom.
      const start = leaving.length ? CARD_LEAVE_MS * 0.55 : 0
      setEntering(new Map(arriving.map((key, index) => [key, start + index * 70])))
      timers.current.push(window.setTimeout(() => setEntering(new Map()), start + arriving.length * 70 + CARD_ENTER_MS))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature])

  // Remember slot positions (offsets ignore transforms) for the next ghost.
  useLayoutEffect(() => {
    const element = hand.current
    if (!element) return
    rects.current = new Map([...element.querySelectorAll<HTMLElement>(':scope > [data-hand-slot]')].map(node => {
      const slot = slots[Number(node.dataset.handSlot)]
      return [slot?.key ?? '', { left: node.offsetLeft, top: node.offsetTop, width: node.offsetWidth, height: node.offsetHeight }]
    }))
  })
  useEffect(() => () => { for (const timer of timers.current) window.clearTimeout(timer) }, [])
  return { hand, ghosts, entering }
}

export function PlayerPanel({ player, name, cards, active, canPlace, selectedId, onSelect, onLock, onEndGame, over, round, hidden, pendingNotes = {} }: Props) {
  const colour = player === 'w' ? 'White' : 'Black'
  const slots: Slot[] = cards.map((card, index) => ({ key: card ? card.id : `hidden-${round}-${index}`, card }))
  const { hand, ghosts, entering } = useHandMotion(slots, hidden)
  const motion = (key: string) => entering.has(key) ? 'card-entering' : ''
  const delay = (key: string) => entering.has(key) ? { animationDelay: `${entering.get(key)}ms` } : undefined
  return <aside className={`player-panel player-panel-${player} ${active ? 'player-active' : ''}`} aria-label={`${name} (${colour}) artifacts`}>
    <div className="hand-heading"><h2 title={`${name}’s artifacts`}>{name}’s artifacts</h2></div>
    <div className="artifact-hand" ref={hand}>
      {slots.map(({ key, card }, index) => card
        ? <Card key={key} card={card} slot={index} className={motion(key)} style={delay(key)} note={pendingNotes[card.id]?.label} disabled={!canPlace || (!!card.pending && !pendingNotes[card.id]?.ready)} selected={selectedId === card.id} onSelect={() => onSelect(card)} onLock={() => onLock(card)} />
        : <HiddenCard key={key} slot={index} className={motion(key)} style={delay(key)} />)}
      {ghosts.map(ghost => <div key={ghost.id} className="card-ghost" style={ghost.rect} inert aria-hidden="true">
        {ghost.card ? <Card card={ghost.card} disabled selected={false} onSelect={() => {}} onLock={() => {}} /> : <HiddenCard className="" />}
      </div>)}
    </div>
    <button className="end-game" disabled={over} onClick={onEndGame} aria-label={`End game: ${name} (${colour}) resigns`}>End game</button>
  </aside>
}

function HiddenCard({ className, slot, style }: { className: string; slot?: number; style?: CSSProperties }) {
  return <article data-hand-slot={slot} className={`artifact-card hidden-card ${className}`} style={style} aria-label="Hidden artifact card"><span aria-hidden="true">?</span></article>
}
