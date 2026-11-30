import { useLayoutEffect, useRef, useState } from 'react'

// The previous chess move as a dotted arrow, styled like the card-targeting
// markers (pale cream, rounded strokes, soft shadow). Presentation only.
type Props = { boardId: string; from?: string; to?: string }
type Geometry = { width: number; height: number; x1: number; y1: number; x2: number; y2: number; size: number }

export function LastMoveArrow({ boardId, from, to }: Props) {
  const container = useRef<HTMLDivElement>(null)
  const [geometry, setGeometry] = useState<Geometry | null>(null)

  useLayoutEffect(() => {
    const element = container.current
    if (!element || !from || !to) { setGeometry(null); return }
    const measure = () => {
      const origin = element.getBoundingClientRect()
      const a = document.getElementById(`${boardId}-square-${from}`)?.getBoundingClientRect()
      const b = document.getElementById(`${boardId}-square-${to}`)?.getBoundingClientRect()
      if (!a || !b) { setGeometry(null); return }
      const center = (rect: DOMRect) => [rect.left - origin.left + rect.width / 2, rect.top - origin.top + rect.height / 2]
      const [x1, y1] = center(a), [cx, cy] = center(b)
      // Stop short of the moved piece so the head never covers it.
      const length = Math.hypot(cx - x1, cy - y1), size = a.width, stop = Math.min(size * 0.36, length / 2)
      setGeometry({ width: origin.width, height: origin.height, x1, y1, x2: cx - (cx - x1) / length * stop, y2: cy - (cy - y1) / length * stop, size })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [boardId, from, to])

  const g = geometry
  let head = '', sx = 0, sy = 0
  if (g) {
    const angle = Math.atan2(g.y2 - g.y1, g.x2 - g.x1), wing = g.size * 0.16
    sx = g.x1 + Math.cos(angle) * g.size * 0.15; sy = g.y1 + Math.sin(angle) * g.size * 0.15 // begin past the origin ring
    const point = (offset: number) => `${g.x2 - wing * Math.cos(angle + offset)},${g.y2 - wing * Math.sin(angle + offset)}`
    head = `${point(0.6)} ${g.x2},${g.y2} ${point(-0.6)}`
  }
  return <div ref={container} className="last-move-arrow" aria-hidden="true">
    {g && <svg width={g.width} height={g.height} viewBox={`0 0 ${g.width} ${g.height}`}>
      <circle cx={g.x1} cy={g.y1} r={g.size * 0.07} className="last-move-origin" />
      <line x1={sx} y1={sy} x2={g.x2} y2={g.y2} className="last-move-line" strokeDasharray={`0 ${Math.max(7, g.size * 0.13)}`} />
      <polyline points={head} className="last-move-head" />
    </svg>}
  </div>
}
