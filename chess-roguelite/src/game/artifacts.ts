import type { Color } from 'chess.js'
export type Rarity = 'Common' | 'Rare' | 'Epic' | 'Legendary'
export type ArtifactId = 'mine' | 'wall' | 'freeze' | 'phoenix-mark' | 'kamikaze' | 'reverse' | 'stasis' | 'gamble' | 'bomb' | 'mimic' | 'hunger' | 'rescue-flag' | 'clear' | 'castle-seal' | 'phase'
export type ArtifactDefinition = {
  id: ArtifactId; name: string; description: string; type: 'Piece' | 'Square'; rarity: Rarity
  visual: { kind: 'placeholder'; symbol: string }
}
export const ARTIFACTS: readonly ArtifactDefinition[] = [
  { id: 'mine', name: 'Mine', description: 'Destroys the first piece of either player to land here. Kings are immune.', type: 'Square', rarity: 'Rare', visual: { kind: 'placeholder', symbol: '✹' } },
  { id: 'wall', name: 'Wall', description: 'Blocks landing and passage until this round ends. Knights can jump over it.', type: 'Square', rarity: 'Common', visual: { kind: 'placeholder', symbol: '▥' } },
  { id: 'freeze', name: 'Freeze', description: 'Freezes the first enemy piece to land here until the round ends.', type: 'Square', rarity: 'Rare', visual: { kind: 'placeholder', symbol: '❄' } },
  { id: 'phoenix-mark', name: 'Phoenix Mark', description: 'Prevents one death, including captures, mines, and Kamikaze.', type: 'Piece', rarity: 'Legendary', visual: { kind: 'placeholder', symbol: '♨' } },
  { id: 'kamikaze', name: 'Kamikaze', description: 'When captured, destroys the attacker too. Cannot destroy a king.', type: 'Piece', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '✦' } },
  { id: 'reverse', name: 'Reverse', description: 'Stays in hand. Next turn, use it free to send this piece back to its previous square, or it fades.', type: 'Piece', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '↶' } },
  { id: 'gamble', name: 'Gamble', description: 'Fortune demands a sacrifice. It may be yours.', type: 'Piece', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '⚄' } },
  { id: 'bomb', name: 'Bomb', description: 'Place on an empty square or a piece other than a king or queen. Detonates at round end, destroying the occupant. Kings and queens are immune.', type: 'Square', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '✺' } },
  { id: 'stasis', name: 'Stasis', description: 'Target an enemy non-king piece. Prevent its movement for the next enemy turn. Existing attachments remain.', type: 'Piece', rarity: 'Rare', visual: { kind: 'placeholder', symbol: '⏸' } },
  { id: 'mimic', name: 'Mimic', description: 'Link your piece to a matching enemy across the ranks. Either move forces its mirror until round end, destroying occupants of either colour. Phoenix protection breaks the link.', type: 'Piece', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '⇅' } },
  { id: 'hunger', name: 'Hunger', description: 'Your next successful enemy capture feeds this piece.', type: 'Piece', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '◬' } },
  { id: 'rescue-flag', name: 'Rescue Flag', description: 'Leave this square to raise a lifeline for your next fallen piece.', type: 'Square', rarity: 'Epic', visual: { kind: 'placeholder', symbol: '⚑' } },
  { id: 'clear', name: 'Clear', description: 'Strip a piece of every lingering effect.', type: 'Piece', rarity: 'Rare', visual: { kind: 'placeholder', symbol: '◌' } },
  { id: 'castle-seal', name: 'Castle Seal', description: 'Deny your opponent any future castling.', type: 'Piece', rarity: 'Rare', visual: { kind: 'placeholder', symbol: '♜' } },
  { id: 'phase', name: 'Phase', description: 'Pass through your own pieces until the round ends.', type: 'Piece', rarity: 'Rare', visual: { kind: 'placeholder', symbol: '♧' } },
]
/** `pending`: a placed Reverse stays in hand until it is activated or lapses. */
export type ArtifactCard = { id: string; owner: Color; locked?: boolean; pending?: boolean; definition: ArtifactDefinition }
export type ArtifactHands = Record<Color, readonly ArtifactCard[]>
function randomStream(key: string) {
  let seed = 2166136261
  for (const char of key) seed = Math.imul(seed ^ char.charCodeAt(0), 16777619)
  return () => {
    seed += 0x6d2b79f5
    let value = Math.imul(seed ^ seed >>> 15, 1 | seed)
    value ^= value + Math.imul(value ^ value >>> 7, 61 | value)
    return ((value ^ value >>> 14) >>> 0) / 4294967296
  }
}
export function dealArtifacts(gameSeed: string, round: number): ArtifactHands {
  function draw(owner: Color) {
    const random = randomStream(`${gameSeed}:${round}:${owner}`)
    const pool = [...ARTIFACTS]
    for (let i = 0; i < 3; i++) {
      const j = i + Math.floor(random() * (pool.length - i))
      ;[pool[i], pool[j]] = [pool[j], pool[i]]
    }
    return pool.slice(0, 3).map(definition => ({ id: `${gameSeed}:${round}:${owner}:${definition.id}`, owner, definition }))
  }
  return { w: draw('w'), b: draw('b') }
}


export function refreshArtifacts(seed: string, round: number, hands: ArtifactHands): ArtifactHands {
  const dealt = dealArtifacts(seed, round)
  const refresh = (owner: Color) => {
    // Locked cards and a pending Reverse survive the refresh.
    const saved = hands[owner].filter(card => card.locked || card.pending)
    const definitions = new Set(saved.map(card => card.definition.id))
    const pool = [...dealt[owner], ...ARTIFACTS.map(definition => ({ id: `${seed}:${round}:${owner}:${definition.id}`, owner, definition }))]
    const next = [...saved]
    for (const card of pool) {
      if (next.length >= 3) break
      if (!definitions.has(card.definition.id)) { next.push(card); definitions.add(card.definition.id) }
    }
    return next
  }
  return { w: refresh('w'), b: refresh('b') }
}



export const artifactRoll = (key: string) => randomStream(key)()










