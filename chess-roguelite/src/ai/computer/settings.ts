import type { SearchSettings } from '../alpha-beta/search.ts'
import { TRAINED_WEIGHTS } from '../alpha-beta/weights.ts'

/** The Computer opponent: the alpha-beta AI at its evaluated 600-node budget, with a
 * wall-clock cap so slower devices still answer promptly (docs/ai.md, "Computer mode"). */
export const COMPUTER_SEARCH: Partial<SearchSettings> = { weights: TRAINED_WEIGHTS, nodes: 600, timeMs: 1500 }
