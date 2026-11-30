import { useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import { defaultPieces } from 'react-chessboard'
import type { GameState } from '../../game/types'
import { boardPieces, moveHints, planAnimation, type BoardPieces, type MoveHint } from './boardAnimation'

// Presentation-only animation layer drawn over the board. It never changes game
// state: when the rendered position changes it slides moved pieces, fades removed
// ones and fades in new ones, while the real board already shows the new position.

export const SLIDE_MS = 250
const FADE_MS = 220
const APPEAR_MS = 180
const EASE = 'cubic-bezier(.25,.8,.25,1)'

type Sprite = { key: string; piece: string; kind: 'slide' | 'fade'; from: string; to: string; fadeAtEnd: boolean }
type Run = { id: number; sprites: Sprite[]; hidden: string[]; appears: string[] }
type Props = { state: GameState; boardId: string; droppedRef?: { current: MoveHint | null } }

const reducedMotion = () => typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

export function BoardAnimator({ state, boardId, droppedRef }: Props) {
  const container = useRef<HTMLDivElement>(null)
  const previous = useRef<{ board: BoardPieces; lastMove: GameState['lastMove'] } | null>(null)
  const nextId = useRef(0)
  const [run, setRun] = useState<Run | null>(null)
  const square = (name: string) => document.getElementById(`${boardId}-square-${name}`)

  // Plan before paint so destination pieces are hidden in the same frame they appear.
  useLayoutEffect(() => {
    const board = boardPieces(state.chess)
    const last = previous.current
    previous.current = { board, lastMove: state.lastMove }
    const drop = droppedRef?.current ?? null
    if (droppedRef) droppedRef.current = null
    if (!last || reducedMotion()) { setRun(null); return }
    const hints = moveHints(last.lastMove, state.lastMove)
      .map(hint => drop && hint.from === drop.from && hint.to === drop.to ? { ...hint, instant: true } : hint)
    const plan = planAnimation(last.board, board, hints)
    if (!plan.slides.length && !plan.fades.length && !plan.appears.length) return
    const id = ++nextId.current
    setRun({
      id,
      sprites: [
        ...plan.fades.map(fade => ({ key: `f-${fade.square}`, piece: fade.piece, kind: 'fade' as const, from: fade.square, to: fade.square, fadeAtEnd: true })),
        ...plan.slides.map(slide => ({ key: `s-${slide.from}-${slide.to}`, piece: slide.piece, kind: 'slide' as const, from: slide.from, to: slide.to, fadeAtEnd: slide.fadeAtEnd })),
      ],
      // The real piece waits under the sliding sprite; new pieces wait to fade in.
      hidden: [...new Set([...plan.slides.map(slide => slide.to), ...plan.appears])],
      appears: plan.appears,
    })
  }, [state, droppedRef])

  // Run the animations, then reveal the real pieces. A newer run supersedes this one.
  useLayoutEffect(() => {
    if (!run || !container.current) return
    const origin = container.current.getBoundingClientRect()
    const rect = (name: string) => square(name)?.getBoundingClientRect()
    const animations: Animation[] = []
    for (const sprite of run.sprites) {
      const element = container.current.querySelector<HTMLElement>(`[data-sprite="${sprite.key}"]`)
      const from = rect(sprite.from), to = rect(sprite.to)
      if (!element || !from || !to) continue
      Object.assign(element.style, { left: `${from.left - origin.left}px`, top: `${from.top - origin.top}px`, width: `${from.width}px`, height: `${from.height}px` })
      if (sprite.kind === 'slide') {
        const dx = to.left - from.left, dy = to.top - from.top
        animations.push(element.animate([{ transform: 'translate(0, 0)' }, { transform: `translate(${dx}px, ${dy}px)` }], { duration: SLIDE_MS, easing: EASE, fill: 'forwards' }))
        if (sprite.fadeAtEnd) animations.push(element.animate([{ opacity: 1 }, { opacity: 0 }], { duration: FADE_MS, delay: SLIDE_MS * 0.6, fill: 'forwards' }))
      } else {
        // Captured or destroyed: stays readable until the attacker nearly arrives.
        animations.push(element.animate([{ opacity: 1, transform: 'scale(1)' }, { opacity: 0, transform: 'scale(.72)' }], { duration: FADE_MS, delay: SLIDE_MS * 0.45, easing: 'ease-in', fill: 'forwards' }))
      }
    }
    let cancelled = false
    Promise.all(animations.map(animation => animation.finished)).catch(() => undefined).then(() => {
      if (cancelled) return
      setRun(current => current?.id === run.id ? null : current)
      for (const name of run.appears) {
        square(name)?.querySelector<HTMLElement>('[data-piece]')?.animate([{ opacity: 0, transform: 'scale(.8)' }, { opacity: 1, transform: 'scale(1)' }], { duration: APPEAR_MS, easing: 'ease-out' })
      }
    })
    return () => { cancelled = true; for (const animation of animations) animation.cancel() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run])

  const hideRules = run?.hidden.map(name => `#${boardId}-square-${name} [data-piece]{visibility:hidden}`).join('') ?? ''
  return <div ref={container} className="board-animator" aria-hidden="true">
    {hideRules && <style>{hideRules}</style>}
    {run?.sprites.map(sprite => {
      const Piece = defaultPieces[sprite.piece]
      const style: CSSProperties = { zIndex: sprite.kind === 'slide' ? 3 : 2 }
      return Piece ? <div key={`${run.id}-${sprite.key}`} data-sprite={sprite.key} className="board-sprite" style={style}><Piece /></div> : null
    })}
  </div>
}
