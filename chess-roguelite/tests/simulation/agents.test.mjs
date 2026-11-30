import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { createRandomAgent, createHeuristicAgent } from '../../src/simulation/agents.ts'

function observation(options = {}) {
  const fen = options.fen ?? '4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1'
  return {
    schemaVersion: 1,
    viewer: 'w',
    toPlay: 'w',
    phase: 'move',
    fen,
    board: new Chess(fen).board().flat().filter(Boolean).map(({ square, type, color }) => ({ square, type, color })),
    hand: [],
    opponentHandCount: 3,
    artifacts: { tiles: [], pieces: [] },
    frozen: [],
    stasis: [],
    mimics: [],
    origins: [],
    currentRound: 1,
    completedTurns: 0,
    movesRemaining: { w: 3, b: 3 },
    check: false,
    actionVisibility: 'visible-candidates',
    actionCandidates: [
      { id: 'capture', kind: 'move', from: 'd1', to: 'd5' },
      { id: 'quiet', kind: 'move', from: 'd1', to: 'd2' },
    ],
    result: { terminal: false, terminated: false, truncated: false, winner: null, reason: null, rewards: { w: 0, b: 0 } },
    ...options,
  }
}

function freeze(value) {
  if (value && typeof value === 'object') {
    Object.values(value).forEach(freeze)
    Object.freeze(value)
  }
  return value
}

test('random policy is reproducible and only selects supplied gameplay actions', () => {
  const obs = freeze(observation({ actionCandidates: [
    { id: 'resign', kind: 'resign' },
    { id: 'lock', kind: 'lock', cardSlot: 0 },
    { id: 'a', kind: 'move', from: 'd1', to: 'd2' },
    { id: 'b', kind: 'move', from: 'd1', to: 'd5' },
    { id: 'c', kind: 'move', from: 'd1', to: 'd3' },
  ] }))
  const first = createRandomAgent('same-policy-seed')
  const second = createRandomAgent('same-policy-seed')
  const sequence = Array.from({ length: 40 }, () => first.choose(obs))
  assert.deepEqual(sequence, Array.from({ length: 40 }, () => second.choose(obs)))
  assert.equal(new Set(sequence).size, 3)
  assert.ok(sequence.every(id => ['a', 'b', 'c'].includes(id)))
})

test('both policies accept an explicit trusted legal list without changing the observation', () => {
  const obs = freeze(observation({ actionCandidates: [{ id: 'candidate', kind: 'move', from: 'd1', to: 'd2' }] }))
  const exact = freeze([{ id: 'authoritative', kind: 'move', from: 'd1', to: 'd5' }])
  for (const create of [createRandomAgent, createHeuristicAgent]) assert.equal(create('seed').choose(obs, exact), 'authoritative')
  assert.equal(obs.actionCandidates[0].id, 'candidate')
})

test('policies return no action for terminal, inactive, or actionless observations', () => {
  for (const create of [createRandomAgent, createHeuristicAgent]) {
    const agent = create('seed')
    assert.equal(agent.choose(observation({ result: { terminal: true } })), null)
    assert.equal(agent.choose(observation({ viewer: 'b' })), null)
    assert.equal(agent.choose(observation({ actionCandidates: [] })), null)
  }
})

test('heuristic favours material captures and queen promotion', () => {
  const agent = createHeuristicAgent('seed')
  assert.equal(agent.choose(freeze(observation())), 'capture')
  const promoting = freeze(observation({
    fen: '4k3/P7/8/8/8/8/8/4K3 w - - 0 1',
    actionCandidates: ['n', 'b', 'r', 'q'].map(promotion => ({ id: promotion, kind: 'move', from: 'a7', to: 'a8', promotion })),
  }))
  assert.equal(agent.choose(promoting), 'q')
})

test('teacher avoids stalemating a bare king when a winning continuation exists', () => {
  const obs = freeze(observation({ fen: '7k/8/5K2/8/4Q3/8/8/8 w - - 0 1', actionCandidates: [
    { id: 'stalemate', kind: 'move', from: 'e4', to: 'g6' },
    { id: 'continue', kind: 'move', from: 'e4', to: 'e7' },
  ] }))
  const position = new Chess(obs.fen)
  position.move({ from: 'e4', to: 'g6' })
  assert.equal(position.isStalemate(), true)
  assert.equal(createHeuristicAgent('conversion').choose(obs), 'continue')
})

test('teacher prevents an immediate public back-rank mate threat', () => {
  const obs = freeze(observation({ fen: '4r1k1/5ppp/8/8/8/2R5/5PPP/6K1 w - - 0 1', actionCandidates: [
    { id: 'ignore-threat', kind: 'move', from: 'c3', to: 'c4' },
    { id: 'defend', kind: 'move', from: 'c3', to: 'c1' },
  ] }))
  const position = new Chess(obs.fen)
  position.move({ from: 'c3', to: 'c4' }); position.move({ from: 'e8', to: 'e1' })
  assert.equal(position.isCheckmate(), true)
  assert.equal(createHeuristicAgent('defense').choose(obs), 'defend')
})

test('teacher skips an optional card to take an available public mate', () => {
  const obs = freeze(observation({ phase: 'artifact', fen: '7k/8/5KQ1/8/8/8/8/8 w - - 0 1', actionCandidates: [
    { id: 'skip', kind: 'skip' },
    { id: 'attach', kind: 'play', cardSlot: 0, artifactId: 'phoenix-mark', target: 'g6' },
  ] }))
  assert.equal(createHeuristicAgent('finish').choose(obs), 'skip')
})

test('heuristic prioritizes Hunger on a pawn with a visible capture opportunity', () => {
  const obs = freeze(observation({
    phase: 'artifact',
    fen: '4k3/8/8/3p4/2P5/8/8/4KB2 w - - 0 1',
    actionCandidates: [
      { id: 'skip', kind: 'skip' },
      { id: 'pawn', kind: 'play', artifactId: 'hunger', target: 'c4', cardSlot: 0 },
      { id: 'bishop', kind: 'play', artifactId: 'hunger', target: 'f1', cardSlot: 0 },
    ],
  }))
  assert.equal(createHeuristicAgent('seed').choose(obs), 'pawn')
})

test('heuristic skips Clear when no visible effect needs clearing', () => {
  const obs = freeze(observation({
    phase: 'artifact',
    actionCandidates: [
      { id: 'skip', kind: 'skip' },
      { id: 'clear', kind: 'play', artifactId: 'clear', target: 'd1', cardSlot: 0 },
    ],
  }))
  assert.equal(createHeuristicAgent('seed').choose(obs), 'skip')
})

test('heuristic avoids a known friendly mine without Phoenix protection', () => {
  const obs = freeze(observation({
    fen: '4k3/8/8/3p4/8/8/8/3RK3 w - - 0 1',
    artifacts: { tiles: [{ square: 'd5', artifactId: 'mine', owner: 'w' }], pieces: [] },
  }))
  assert.equal(createHeuristicAgent('seed').choose(obs), 'quiet')
})

test('heuristic finishes public queen and rook mates for either player', () => {
  const cases = [
    ['7k/8/5KQ1/8/8/8/8/8 w - - 0 1', 'w', 'g6', 'g7', 'e4'],
    ['8/8/8/8/8/5kq1/8/7K b - - 0 1', 'b', 'g3', 'g2', 'e5'],
    ['7k/8/6K1/8/8/8/8/R7 w - - 0 1', 'w', 'a1', 'a8', 'a4'],
    ['r7/8/8/8/8/6k1/8/7K b - - 0 1', 'b', 'a8', 'a1', 'a5'],
  ]
  for (const [fen, player, from, mate, quiet] of cases) {
    const verification = new Chess(fen)
    verification.move({ from, to: mate })
    assert.equal(verification.isCheckmate(), true, `${player} ${from}-${mate}`)
    const obs = freeze(observation({
      fen, viewer: player, toPlay: player,
      actionCandidates: [
        { id: 'quiet', kind: 'move', from, to: quiet },
        { id: 'mate', kind: 'move', from, to: mate },
      ],
    }))
    const before = JSON.stringify(obs)
    assert.equal(createHeuristicAgent('mate-teacher').choose(obs), 'mate', `${player} ${from}-${mate}`)
    assert.equal(JSON.stringify(obs), before)
    // A second decision also checks that successful previews have been undone.
    assert.equal(createHeuristicAgent('mate-teacher').choose(obs), 'mate')
  }
})

test('heuristic gives ordinary public checks a small preference over quiet centralization', () => {
  const obs = freeze(observation({
    fen: '7k/8/8/8/8/4Q3/8/K7 w - - 0 1',
    actionCandidates: [
      { id: 'quiet', kind: 'move', from: 'e3', to: 'd3' },
      { id: 'check', kind: 'move', from: 'e3', to: 'h3' },
    ],
  }))
  assert.equal(createHeuristicAgent('check-teacher').choose(obs), 'check')
})

test('heuristic retains custom Phase candidates when standard previews reject them', () => {
  const fen = '7k/8/8/8/q7/8/P7/R6K w - - 0 1'
  assert.throws(() => new Chess(fen).move({ from: 'a1', to: 'a4' }))
  const obs = freeze(observation({
    fen,
    artifacts: { tiles: [], pieces: [{ square: 'a1', artifactId: 'phase', owner: 'w' }] },
    actionCandidates: [
      { id: 'phase-capture', kind: 'move', from: 'a1', to: 'a4' },
      { id: 'quiet', kind: 'move', from: 'h1', to: 'g1' },
    ],
  }))
  const before = JSON.stringify(obs)
  assert.equal(createHeuristicAgent('phase-teacher').choose(obs), 'phase-capture')
  assert.equal(JSON.stringify(obs), before)
})

test('known lethal mines suppress standard mate hints unless the mover has its own Phoenix', () => {
  for (const protectedByPhoenix of [false, true]) {
    const obs = freeze(observation({
      fen: '7k/8/5KQ1/8/8/8/8/8 w - - 0 1',
      artifacts: {
        tiles: [{ square: 'g7', artifactId: 'mine', owner: 'w' }],
        pieces: protectedByPhoenix ? [{ square: 'g6', artifactId: 'phoenix-mark', owner: 'w' }] : [],
      },
      actionCandidates: [
        { id: 'apparent-mate', kind: 'move', from: 'g6', to: 'g7' },
        { id: 'quiet', kind: 'move', from: 'g6', to: 'g5' },
      ],
    }))
    assert.equal(createHeuristicAgent('mine-mate').choose(obs), protectedByPhoenix ? 'apparent-mate' : 'quiet')
  }
})
