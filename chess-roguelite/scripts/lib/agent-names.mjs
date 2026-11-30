import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { basename } from 'node:path'

/** A readable agent name from an agent spec string and its network file. */
export function describeAgent(spec, network) {
  const net = network ? basename(String(network)).replace(/\.wcnet$/, '') : null
  if (spec === 'heuristic' || spec === 'random') return spec
  if (spec.startsWith('search')) return `alpha-beta (${spec.match(/nodes=(\d+)/)?.[1] ?? 600} nodes)`
  if (spec === 'net') return `${net}, policy only`
  const mode = /mode=pimc/.test(spec) ? 'PIMC' : 'ISMCTS'
  const sims = spec.match(/sims=(\d+)/)?.[1] ?? '128', belief = spec.match(/belief=(\w+)/)?.[1]
  return `${net} + ${mode} ${sims}${belief && belief !== 'full' ? ` (belief ${belief})` : ''}`
}

/** Identifies network files by content: a copy (same SHA-256), such as
 * models/az-v1-champion-0003.wcnet, maps to the first path seen with those bytes. Paths
 * that no longer exist are returned unchanged. */
export function networkNamer() {
  const names = new Map()
  return path => {
    if (!path || !existsSync(path)) return path
    const hash = createHash('sha256').update(readFileSync(path)).digest('hex')
    if (!names.has(hash)) names.set(hash, path)
    return names.get(hash)
  }
}
