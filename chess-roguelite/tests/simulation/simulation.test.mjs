import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess, Move } from 'chess.js'
import { HeadlessGame } from '../../src/simulation/environment.ts'
import { createRandomAgent } from '../../src/simulation/agents.ts'
import { createGameState, dispatchGame, gameStatus } from '../../src/game/state.ts'
import { actionCatalogue } from '../../src/game/actions.ts'
import { ARTIFACTS, artifactRoll, dealArtifacts } from '../../src/game/artifacts.ts'
import { candidateMoves, gamePositionKey, standardMoves } from '../../src/game/artifactRules.ts'
import { visibleGameState } from '../../src/game/visibility.ts'

function seedWith(id) {
  for (let i = 0; i < 1000; i++) if (dealArtifacts(`fixture-${i}`, 1).w.some(card => card.definition.id === id)) return `fixture-${i}`
  throw new Error(`No seed for ${id}`)
}
function step(game, id, player = game.currentPlayer()) {
  const result = game.step(id, player)
  assert.equal(result.accepted, true, `${id}: ${result.error}`)
  return result
}
function move(game, from, to) {
  step(game, 'v1:skip')
  return step(game, `v1:move:${from}:${to}:-`)
}

test('seeded reset and action replay reproduce full matches, rounds, hands and statistics', () => {
  const game = new HeadlessGame({ seed: 'replay', maxTurns: 24 })
  const agent = createRandomAgent('policy')
  while (!game.result().terminal) step(game, agent.choose(game.observe(game.currentPlayer()), game.legalActions()))
  const before = { w: game.observe('w'), b: game.observe('b'), stats: game.statistics(), history: game.history() }
  assert.ok(before.stats.completedTurns >= 6)
  assert.ok(before.history.some(record => record.action.kind === 'play'))
  const initial = game.reset('replay')
  assert.equal(initial.currentRound, 1)
  assert.equal(initial.completedTurns, 0)
  assert.equal(game.statistics().actions, 0)
  for (const record of before.history) step(game, record.action.id, record.player)
  assert.deepEqual({ w: game.observe('w'), b: game.observe('b'), stats: game.statistics(), history: game.history() }, before)
  assert.deepEqual(new HeadlessGame({ seed: 'replay' }).observe('w'), initial)
})

test('Gamble and Hunger random outcomes replay deterministically through the headless dispatcher', () => {
  for (const id of ['gamble', 'hunger']) {
    const game = new HeadlessGame({ seed: seedWith(id) })
    const slot = game.observe('w').hand.find(card => card.artifactId === id).slot
    step(game, `v1:play:${slot}:e2`)
    if (id === 'hunger') {
      step(game, 'v1:move:e2:e4:-')
      move(game, 'd7', 'd5')
      move(game, 'e4', 'd5')
      assert.ok(['n', 'b', 'r'].includes(game.observe('w').board.find(piece => piece.square === 'd5').type))
    }
    const before = game.observe('w'), history = game.history()
    game.reset()
    for (const record of history) step(game, record.action.id)
    assert.deepEqual(game.observe('w'), before)
  }
})

test('observations are allowlisted, detached, player-specific and contain no seeds or instance IDs', () => {
  const seed = 'NEVER-EXPOSE-THIS-SEED'
  const game = new HeadlessGame({ seed })
  const original = game.observe('w')
  assert.equal(original.hand.length, 3)
  assert.equal(original.opponentHandCount, 3)
  assert.deepEqual(game.observe('b').actionCandidates, [])
  assert.deepEqual(original.hand.map(card => card.artifactId), dealArtifacts(seed, 1).w.map(card => card.definition.id))
  for (const observation of [original, game.observe('b')]) {
    const serialized = JSON.stringify(observation)
    assert.ok(!serialized.includes(seed))
    for (const key of ['seed', 'hands', 'previous', 'positions', 'actionLog', 'cardId', 'attachedAt', 'lastMove']) assert.ok(!serialized.includes(`"${key}":`), key)
    assert.ok(observation.hand.every(card => !('id' in card)))
  }
  const observed = game.observe('w')
  observed.hand[0].name = 'MUTATED'
  observed.board.length = 0
  observed.actionCandidates[0].id = 'MUTATED'
  observed.result.rewards.w = 999
  assert.deepEqual(game.observe('w'), original)
  const actions = game.legalActions()
  actions[0].id = 'MUTATED'
  assert.ok(game.legalActions().every(action => action.id !== 'MUTATED'))
})

test('hidden tile locations do not leak through observation candidates; trusted oracle is separate', () => {
  const game = new HeadlessGame({ seed: seedWith('wall') })
  const slot = game.observe('w').hand.find(card => card.artifactId === 'wall').slot
  step(game, `v1:play:${slot}:e6`)
  assert.equal(game.observe('w').artifacts.tiles[0].square, 'e6')
  step(game, 'v1:move:g1:f3:-')
  step(game, 'v1:skip')
  const black = game.observe('b')
  assert.deepEqual(black.artifacts, { tiles: [], pieces: [] })
  assert.equal(black.actionVisibility, 'visible-candidates')
  assert.ok(black.actionCandidates.some(action => action.id === 'v1:move:e7:e5:-'))
  assert.ok(!game.legalActions().some(action => action.id === 'v1:move:e7:e5:-'))
  const failed = game.step('v1:move:e7:e5:-', 'b')
  assert.equal(failed.error, 'That action is unavailable.')
  assert.ok(!JSON.stringify(failed).includes('wall'))
  assert.ok(!JSON.stringify(failed).includes('e6'))
  assert.deepEqual(game.observe('b'), black)
})

test('own attachments on enemy pieces and immobilization markers stay private to their caster', () => {
  const game = new HeadlessGame({ seed: seedWith('stasis') })
  const slot = game.observe('w').hand.find(card => card.artifactId === 'stasis').slot
  step(game, `v1:play:${slot}:b8`)
  assert.deepEqual(game.observe('w').stasis, [{ square: 'b8', owner: 'w', remainingMoves: 2 }])
  step(game, 'v1:move:e2:e4:-')
  assert.deepEqual(game.observe('b').stasis, [])
  assert.deepEqual(game.observe('b').artifacts.pieces, [])
  assert.equal(game.observe('w').stasis[0].remainingMoves, 1)
})

test('invalid, wrong-player and wrong-phase actions are atomic and generic', () => {
  const game = new HeadlessGame({ seed: 'invalid' })
  const before = game.observe('w')
  for (const [id, player] of [['v1:skip', 'b'], ['v1:move:e2:e4:-', 'w'], ['v1:play:999:e4', 'w'], ['v2:skip', 'w']]) {
    assert.deepEqual(game.step(id, player).error, 'That action is unavailable.')
    assert.deepEqual(game.observe('w'), before)
  }
  assert.equal(game.history().length, 0)
  assert.equal(game.statistics().invalidActions, 4)
  step(game, 'v1:skip')
  assert.equal(game.step('v1:skip').accepted, false)
})

test('checkmate, repetition draw and resignation return terminal zero-sum rewards', () => {
  const mate = new HeadlessGame({ seed: 'mate' })
  for (const [from, to] of [['f2', 'f3'], ['e7', 'e5'], ['g2', 'g4'], ['d8', 'h4']]) move(mate, from, to)
  assert.deepEqual(mate.result(), { terminal: true, terminated: true, truncated: false, winner: 'b', reason: 'checkmate', rewards: { w: -1, b: 1 } })
  assert.deepEqual(mate.legalActions(), [])
  assert.equal(mate.step('v1:skip').accepted, false)
  const draw = new HeadlessGame({ seed: 'draw' })
  for (let i = 0; i < 2; i++) for (const [from, to] of [['g1', 'f3'], ['g8', 'f6'], ['f3', 'g1'], ['f6', 'g8']]) move(draw, from, to)
  assert.equal(draw.result().terminal, false, 'The player still has an artifact decision')
  step(draw, 'v1:skip')
  assert.equal(draw.result().reason, 'threefold')
  assert.deepEqual(draw.result().rewards, { w: 0, b: 0 })
  const resign = new HeadlessGame({ seed: 'resign', includeControls: true })
  step(resign, 'v1:resign')
  assert.equal(resign.result().reason, 'resignation')
  assert.equal(resign.result().winner, 'b')
})

test('turn and attempt caps truncate independently, including invalid and free control loops', () => {
  const game = new HeadlessGame({ seed: 'cap', maxTurns: 1 })
  move(game, 'e2', 'e4')
  assert.equal(game.result().reason, 'max-turns')
  assert.equal(game.result().terminated, false)
  assert.equal(game.result().truncated, true)
  assert.deepEqual(game.result().rewards, { w: 0, b: 0 })
  for (const includeControls of [true, false]) {
    const bounded = new HeadlessGame({ maxActions: 3, includeControls })
    for (let i = 0; i < 3; i++) bounded.step(includeControls ? 'v1:lock:0' : 'garbage')
    assert.equal(bounded.result().reason, 'max-actions')
    assert.equal(bounded.statistics().completedTurns, 0)
    assert.equal(bounded.statistics().invalidActions, includeControls ? 0 : 3)
  }
  for (const options of [{ maxActions: 0 }, { maxTurns: 0 }, { maxTurns: Infinity }, { maxActions: 1.5 }]) assert.throws(() => new HeadlessGame(options), RangeError)
})

test('history and artifact statistics are detached admin records with canonical, seed-free action IDs', () => {
  const game = new HeadlessGame({ seed: seedWith('hunger') })
  const action = game.legalActions().find(action => action.artifactId === 'hunger')
  step(game, action.id)
  const history = game.history()
  assert.equal(history[0].action.artifactId, 'hunger')
  assert.equal(history[0].completedTurns, 0)
  assert.equal(game.statistics().artifactUsage.hunger, 1)
  history[0].action.id = 'MUTATED'
  const statistics = game.statistics()
  statistics.artifactUsage.hunger = 999
  assert.equal(game.statistics().artifactUsage.hunger, 1)
  assert.equal(game.history()[0].action.id, action.id)
  assert.ok(!JSON.stringify(game.history()).includes(seedWith('hunger')))
})

test('abort records errors even at the attempt limit, is idempotent, and never replaces a natural result', () => {
  const game = new HeadlessGame({ maxActions: 1 })
  game.step('invalid')
  assert.equal(game.result().reason, 'max-actions')
  game.abort()
  game.abort()
  assert.equal(game.result().reason, 'simulation-error')
  assert.equal(game.statistics().simulationErrors, 1)
  const finished = new HeadlessGame({ includeControls: true })
  step(finished, 'v1:resign')
  finished.abort()
  assert.equal(finished.result().reason, 'resignation')
  assert.equal(finished.statistics().simulationErrors, 0)
})

// Simulation audit regressions: engine fast paths, caches, privacy and determinism.
const card = (id, owner, attachedAt = 0) => ({ id: `audit:${owner}:${id}`, owner, attachedAt, definition: ARTIFACTS.find(a => a.id === id) })

// Artifact-heavy seeded play through the exact catalogue, yielding every state.
function* artifactHeavyStates(seed, limit) {
  let state = createGameState(seed)
  for (let index = 0; index < limit && !gameStatus(state).over; index++) {
    yield state
    const entries = actionCatalogue(state)
    const plays = entries.filter(entry => entry.option.kind === 'play' || entry.option.kind === 'activate')
    const pool = plays.length && artifactRoll(`${seed}:mode:${index}`) < 0.7 ? plays : entries
    const entry = pool[Math.floor(artifactRoll(`${seed}:pick:${index}`) * pool.length)]
    const result = dispatchGame(state, entry.action)
    assert.equal(result.error, null, entry.option.id)
    state = result.state
  }
}

function playPrivately(game, agents) {
  const player = game.currentPlayer()
  const observation = game.observe(player)
  return { observation, step: game.step(agents[player].choose(observation) ?? 'v1:skip', player) }
}

test('fast standard-move resolution equals chess.js move() for every generated candidate', () => {
  let checked = 0
  for (const state of artifactHeavyStates('audit:fast-path', 120)) {
    for (const move of state.chess.moves({ verbose: true })) {
      const replayed = new Chess(state.chess.fen())
      replayed.move({ from: move.from, to: move.to, promotion: move.promotion })
      assert.equal(new Chess(move.after).fen(), replayed.fen(), `${move.before} ${move.lan}`)
      checked++
    }
  }
  assert.ok(checked > 1000)
})

test('the content-keyed move cache never serves hidden-effect results to the private projection', () => {
  const state = createGameState('audit:cache')
  state.phase = 'move'
  // Black's hidden wall blocks e2-e4 for real, but White cannot see it.
  state.artifacts.tiles.e4 = card('wall', 'b')
  const full = candidateMoves(state).map(move => move.lan)
  const visible = candidateMoves(visibleGameState(state, 'w')).map(move => move.lan)
  assert.ok(!full.includes('e2e4'))
  assert.ok(visible.includes('e2e4'))
  // Same order reversed: a visible computation must not satisfy the full lookup.
  const fresh = createGameState('audit:cache-2')
  fresh.phase = 'move'
  assert.ok(candidateMoves(visibleGameState(fresh, 'w')).some(move => move.lan === 'e2e4'))
  fresh.artifacts.tiles.e4 = card('wall', 'b')
  assert.ok(!candidateMoves(fresh).some(move => move.lan === 'e2e4'), 'in-place fixture edits change the key')
})

test('interleaved games in one process match separately played games exactly', () => {
  const play = (seeds, interleave) => {
    const games = seeds.map(seed => new HeadlessGame({ seed, maxTurns: 40, maxActions: 300 }))
    const agents = seeds.map(seed => ({ w: createRandomAgent(`${seed}:w`), b: createRandomAgent(`${seed}:b`) }))
    const observations = seeds.map(() => [])
    if (interleave) {
      while (games.some(game => !game.result().terminal)) games.forEach((game, index) => {
        if (!game.result().terminal) observations[index].push(JSON.stringify(playPrivately(game, agents[index])))
      })
    } else games.forEach((game, index) => { while (!game.result().terminal) observations[index].push(JSON.stringify(playPrivately(game, agents[index]))) })
    return games.map((game, index) => ({ history: game.history(), result: game.result(), statistics: game.statistics(), observations: observations[index] }))
  }
  const seeds = ['audit:interleave:a', 'audit:interleave:b', 'audit:interleave:c']
  assert.deepEqual(play(seeds, true), play(seeds, false))
})

test('a player observation is independent of the opponent hand and hidden opponent effects', () => {
  for (const state of artifactHeavyStates('audit:noninterference', 60)) {
    const viewer = state.chess.turn(), enemy = viewer === 'w' ? 'b' : 'w'
    const altered = { ...state, hands: { ...state.hands, [enemy]: ['mine', 'gamble', 'phase'].slice(0, state.hands[enemy].length).map(id => card(id, enemy)) } }
    const base = new HeadlessGame({ initialState: state, seed: state.seed })
    const other = new HeadlessGame({ initialState: altered, seed: state.seed })
    assert.deepEqual(other.observe(viewer), base.observe(viewer))
    const empty = Object.keys(Object.fromEntries(state.chess.board().flat().filter(Boolean).map(piece => [piece.square, 1])))
    const square = ['a3', 'h3', 'a6', 'h6', 'd4', 'e5'].find(candidate => !empty.includes(candidate) && !state.artifacts.tiles[candidate])
    if (!square) continue
    const trapped = { ...state, artifacts: { ...state.artifacts, tiles: { ...state.artifacts.tiles, [square]: card('freeze', enemy) } } }
    trapped.positions = [...state.positions.slice(0, -1), gamePositionKey(trapped)]
    const hidden = new HeadlessGame({ initialState: trapped, seed: state.seed }).observe(viewer)
    assert.deepEqual(hidden, base.observe(viewer), `hidden ${enemy} Freeze on ${square} changed ${viewer}'s observation`)
  }
})

test('memoized candidates stay detached and are refreshed after every accepted action', () => {
  const game = new HeadlessGame({ seed: 'audit:memo' })
  const first = game.observe('w')
  first.actionCandidates[0].id = 'tampered'
  first.actionCandidates.length = 0
  assert.ok(game.observe('w').actionCandidates.some(action => action.id === 'v1:skip'))
  assert.equal(game.step('v1:skip', 'w').accepted, true)
  const moves = game.observe('w').actionCandidates
  assert.ok(moves.every(action => action.kind === 'move'))
  assert.equal(game.observe('b').actionCandidates.length, 0)
  const rejected = game.step('v1:move:e2:e5:-', 'w')
  assert.equal(rejected.accepted, false)
  assert.deepEqual(game.observe('w').actionCandidates, moves)
})

test('rewards are zero-sum for natural endings and zero for truncations', () => {
  for (const seed of ['audit:reward:1', 'audit:reward:2', 'audit:reward:3', 'audit:reward:4']) {
    const game = new HeadlessGame({ seed, maxTurns: 60, maxActions: 400 })
    const agents = { w: createRandomAgent(`${seed}w`), b: createRandomAgent(`${seed}b`) }
    while (!game.result().terminal) playPrivately(game, agents)
    const result = game.result()
    assert.equal(result.rewards.w + result.rewards.b, 0)
    assert.notEqual(result.terminated, result.truncated)
    if (result.truncated || !result.winner) assert.deepEqual(result.rewards, { w: 0, b: 0 })
    else assert.equal(result.rewards[result.winner], 1)
  }
})

test('the lazy-SAN move generator equals chess.js verbose moves field for field', () => {
  const special = ['r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3',
    '1r5k/P7/8/8/8/8/6p1/4K2R b K - 0 1', '7k/8/5KQ1/8/8/8/8/8 w - - 0 1', '4k3/8/8/2b5/8/8/3P4/4K3 w - - 0 1']
  const fens = [...special, ...[...artifactHeavyStates('audit:generator', 80)].map(state => state.chess.fen())]
  const fields = ['color', 'piece', 'from', 'to', 'san', 'lan', 'before', 'after', 'flags', 'captured', 'promotion']
  let checked = 0
  for (const fen of fens) {
    const chess = new Chess(fen)
    const expected = new Chess(fen).moves({ verbose: true })
    const actual = standardMoves(chess)
    assert.equal(chess.fen(), fen, 'generation restores the position')
    assert.equal(actual.length, expected.length, fen)
    actual.forEach((move, index) => {
      assert.ok(move instanceof Move)
      for (const field of fields) assert.equal(move[field], expected[index][field], `${fen} ${field}`)
      for (const method of ['isCapture', 'isPromotion', 'isEnPassant', 'isKingsideCastle', 'isQueensideCastle', 'isBigPawn']) assert.equal(move[method](), expected[index][method]())
      checked++
    })
  }
  assert.ok(checked > 1000)
})
