import { useEffect, useRef } from 'react'
type Props = { open: boolean; title: string; description: string; onPlayAgain: () => void; onMenu: () => void; playAgainLabel?: string; playAgainDisabled?: boolean }
export function ResultDialog({ open, title, description, onPlayAgain, onMenu, playAgainLabel = 'Play again', playAgainDisabled = false }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const element = dialog.current
    if (!element) return
    if (open && !element.open) element.showModal()
    else if (!open && element.open) element.close()
    return () => { if (element.open) element.close() }
  }, [open])
  return <dialog ref={dialog} className="end-game-dialog result-dialog" aria-labelledby="result-title" aria-describedby="result-description" onCancel={event => event.preventDefault()}>
    <div className="end-game-dialog-content">
      <span className="result-symbol" aria-hidden="true">{title === 'Draw' ? '½' : '♔'}</span>
      <h2 id="result-title">{title}</h2>
      <p id="result-description">{description}</p>
      <div className="end-game-dialog-actions"><button className="dialog-cancel" onClick={onMenu}>Main menu</button><button autoFocus className="dialog-play-again" onClick={onPlayAgain} disabled={playAgainDisabled}>{playAgainLabel}</button></div>
    </div>
  </dialog>
}
