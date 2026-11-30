import { createSearchAgent } from '../alpha-beta/search.ts'
import { COMPUTER_SEARCH } from './settings.ts'
import type { Chooser } from './turn.ts'

/** A chooser backed by a Web Worker, so search never blocks rendering. Where workers are
 * unavailable it falls back to the same alpha-beta agent in-thread. */
export function createComputerChooser(): { choose: Chooser; dispose: () => void } {
  let worker: Worker | null
  try { worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }) } catch { worker = null }
  if (!worker) {
    const agent = createSearchAgent(COMPUTER_SEARCH)
    return { choose: async (observation, proposals) => agent.choose(observation, proposals), dispose: () => {} }
  }
  const active = worker
  const pending = new Map<number, (choice: string | null) => void>()
  let next = 0
  const settleAll = () => { for (const resolve of pending.values()) resolve(null); pending.clear() }
  active.onmessage = ({ data }: MessageEvent<{ id: number; choice: string | null }>) => { pending.get(data.id)?.(data.choice); pending.delete(data.id) }
  active.onerror = settleAll
  return {
    choose: (observation, proposals) => new Promise(resolve => {
      const id = next++
      pending.set(id, resolve)
      active.postMessage({ id, observation, proposals })
    }),
    dispose: () => { active.terminate(); settleAll() },
  }
}
