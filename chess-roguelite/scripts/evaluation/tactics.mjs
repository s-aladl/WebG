// Solve rate of agents on the tactical positions (tests/fixtures/tactics.json).
//
//   node --experimental-strip-types scripts/evaluation/tactics.mjs --agent search:nodes=600 --agent mcts:sims=128 --network champion.wcnet
import { readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { createAgent } from '../../src/ai/match.ts'
import { parsePrior } from '../../src/ai/network/mcts/beliefPrior.ts'
import { PolicyValueNetwork } from '../../src/ai/network/inference.ts'
import { observe, solved, tacticalPositions } from '../lib/tactics-suite.mjs'

const { values } = parseArgs({ options: { agent: { type: 'string', multiple: true }, network: { type: 'string' }, prior: { type: 'string', default: 'models/belief-prior.json' }, output: { type: 'string' } } })
const network = values.network ? new PolicyValueNetwork(readFileSync(values.network)) : undefined
const prior = parsePrior(JSON.parse(readFileSync(values.prior, 'utf8')))
const positions = tacticalPositions()
const report = []
for (const spec of values.agent ?? ['search:nodes=600']) {
  const rows = positions.map(position => {
    const agent = createAgent(spec, `tactics:${position.id}`, undefined, { network, prior })
    const choice = agent.choose(observe(position))
    return { id: position.id, theme: position.theme, choice, solved: solved(position, choice) }
  })
  const rate = theme => { const subset = rows.filter(row => !theme || row.theme === theme); return `${subset.filter(row => row.solved).length}/${subset.length}` }
  report.push({ agent: spec, network: values.network ?? null, solved: rate(), chess: rate('chess'), artifact: rate('artifact'), positions: rows })
  console.log(`${spec}: ${rate()} (chess ${rate('chess')}, artifact ${rate('artifact')})  missed: ${rows.filter(row => !row.solved).map(row => `${row.id}=${row.choice}`).join(', ') || 'none'}`)
}
if (values.output) (await import('node:fs')).writeFileSync(values.output, `${JSON.stringify(report, null, 2)}\n`)
