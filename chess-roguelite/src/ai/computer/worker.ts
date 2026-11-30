// Web Worker running the Computer opponent's alpha-beta search off the main thread. It
// receives only the computer seat's private observation and visible proposals; never game state.
import type { ActionOption, Observation } from '../../simulation/protocol.ts'
import { createSearchAgent } from '../alpha-beta/search.ts'
import { COMPUTER_SEARCH } from './settings.ts'

type Request = { id: number; observation: Observation; proposals: ActionOption[] }
const agent = createSearchAgent(COMPUTER_SEARCH)
const scope = self as unknown as { onmessage: ((event: MessageEvent<Request>) => void) | null; postMessage: (message: unknown) => void }

scope.onmessage = ({ data }) => {
  let choice: string | null
  try { choice = agent.choose(data.observation, data.proposals) } catch { choice = null }
  scope.postMessage({ id: data.id, choice })
}
