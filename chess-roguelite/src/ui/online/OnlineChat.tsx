import { useEffect, useLayoutEffect, useRef, useState, type FormEvent } from 'react'
import { CHAT_MAX_LENGTH, type ChatMessage } from '../../online/rooms'
import './OnlineChat.css'

type Props = {
  messages: readonly ChatMessage[]
  opponent: string
  /** Why sending is unavailable (offline, opponent left), or null. */
  disabledReason: string | null
  /** Resolves when the server accepted the message; rejects with a message to show. */
  onSend: (text: string) => Promise<void>
}

const time = (at: number) => new Date(at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

/** A small chat with the opponent, below an online game. Text only; React escapes it. */
export function OnlineChat({ messages, opponent, disabledReason, onSend }: Props) {
  const [draft, setDraft] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const [visible, setVisible] = useState(true)
  // The newest message id when the chat last left the screen; later ones are unread.
  const [seen, setSeen] = useState(0)
  const section = useRef<HTMLElement>(null)
  const list = useRef<HTMLOListElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const last = messages.at(-1)
  const lastId = useRef(0)
  useEffect(() => { lastId.current = last?.id ?? 0 })

  // Is the chat on screen? (On phones it sits below both hands.)
  useEffect(() => {
    const element = section.current
    if (!element || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(([entry]) => {
      setVisible(entry.isIntersecting)
      if (!entry.isIntersecting) setSeen(lastId.current)
    }, { threshold: 0.4 })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  // Keep the newest message in view, unless the reader scrolled up to older ones.
  const pinned = useRef(true)
  useLayoutEffect(() => {
    const element = list.current
    if (element && pinned.current) element.scrollTop = element.scrollHeight
  }, [last?.id])

  const unread = visible ? 0 : messages.filter(message => !message.mine && message.id > seen).length
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const text = draft.trim()
    if (!text || sending || disabledReason) return
    setSending(true); setError('')
    try { await onSend(text); setDraft(''); pinned.current = true } catch (failure) { setError(failure instanceof Error ? failure.message : 'Message not sent.') }
    setSending(false)
    input.current?.focus()
  }
  function jump() {
    section.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    input.current?.focus({ preventScroll: true })
  }

  return <>
    <section ref={section} className="online-chat" aria-labelledby="online-chat-title">
      <h2 id="online-chat-title">Chat <span>with {opponent}</span></h2>
      <ol ref={list} className="chat-messages" aria-live="polite" aria-relevant="additions"
        onScroll={event => { const element = event.currentTarget; pinned.current = element.scrollHeight - element.scrollTop - element.clientHeight < 24 }}>
        {messages.length === 0 && <li className="chat-empty">No messages yet. Say hello.</li>}
        {messages.map(message => <li key={message.id} className={`chat-message ${message.mine ? 'chat-mine' : 'chat-theirs'}`}>
          <span className="chat-meta">{message.mine ? 'You' : message.name} · <time dateTime={new Date(message.at).toISOString()}>{time(message.at)}</time></span>
          <span className="chat-text">{message.text}</span>
        </li>)}
      </ol>
      <form className="chat-form" onSubmit={submit}>
        <label className="visually-hidden" htmlFor="chat-input">Message {opponent}</label>
        <input ref={input} id="chat-input" type="text" value={draft} maxLength={CHAT_MAX_LENGTH} autoComplete="off" enterKeyHint="send"
          placeholder={disabledReason ?? `Message ${opponent}…`} disabled={!!disabledReason} onChange={event => { setDraft(event.target.value); setError('') }} />
        <button type="submit" disabled={!draft.trim() || sending || !!disabledReason}>Send</button>
      </form>
      {error && <p className="chat-error" role="alert">{error}</p>}
    </section>
    {unread > 0 && !visible && <button type="button" className="chat-unread" onClick={jump}>
      <span aria-hidden="true">💬</span> {unread === 1 ? `New message from ${opponent}` : `${unread} new messages from ${opponent}`}
    </button>}
  </>
}
