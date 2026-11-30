import test from 'node:test'
import assert from 'node:assert/strict'
import { createGameState, moveGame, undoGame, dispatchGame, gameStatus } from '../../src/game/state.ts'
const opening = [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4'],['g8','f6'],['d2','d3'],['f8','c5'],['c2','c3'],['d7','d6'],['e1','g1'],['e8','g8']]
function skip(state) { const result = dispatchGame(state,{type:'skip'}); assert.equal(result.error,null); return result.state }
test('two rounds of six completed turns, phases, counters, events and castling', () => {
  let state = createGameState()
  for (let i = 0; i < 12; i++) {
    assert.equal(state.phase,'artifact')
    assert.equal(state.round.currentRound,Math.floor(i/6)+1)
    assert.equal(state.round.movesWithinRound,i%6)
    assert.deepEqual(state.round.movesRemaining,{w:3-Math.ceil((i%6)/2), b:3-Math.floor((i%6)/2)})
    assert.equal(state.chess.turn(),i%2?'b':'w')
    assert.equal(moveGame(state,...opening[i]),null)
    const prepared = skip(state)
    assert.equal(prepared.completedMoves,i)
    const result = moveGame(prepared,...opening[i]); assert.ok(result)
    assert.deepEqual(result.events,(i+1)%6 ? [] : [{ type:'roundStarted',round:Math.floor((i+1)/6)+1 }])
    state = result.state
  }
  assert.equal(state.round.currentRound,3)
  assert.equal(state.completedMoves,12)
  assert.equal(state.chess.get('g1').type,'k'); assert.equal(state.chess.get('g8').type,'k')
})
test('undo restores phase actions, moves, positions, counters and round hands', () => {
  let state = createGameState()
  const snapshots = [state]
  for (const pair of opening) {
    state = skip(state); snapshots.push(state)
    state = moveGame(state,...pair).state; snapshots.push(state)
  }
  for (let i = snapshots.length-2;i>=0;i--) { state = undoGame(state).state; assert.strictEqual(state,snapshots[i]) }
  assert.equal(undoGame(state),null)
  assert.deepEqual(createGameState().round,state.round)
})
test('checkmate and repetition are still detected with explicit completed turns', () => {
  // Fixed seed and no remaining cards: a random hand can hold a real escape (e.g. Phase).
  let state = createGameState('rounds:fools-mate')
  for (const pair of [['f2','f3'],['e7','e5'],['g2','g4'],['d8','h4']]) state=moveGame(skip(state),...pair).state
  state = { ...state, hands: { w: [], b: [] } }
  assert.equal(gameStatus(state).title,'Black wins')
  assert.equal(state.completedMoves,4)
  assert.equal(dispatchGame(state,{type:'skip'}).error,'The game has ended.')
  state = createGameState('rounds:repetition')
  for (const pair of [...Array(2)].flatMap(()=>[['g1','f3'],['g8','f6'],['f3','g1'],['f6','g8']])) state=moveGame(skip(state),...pair).state
  assert.equal(gameStatus(state).over,false,'Artifact Phase can break the repeated position before adjudication')
  state = skip(state)
  assert.equal(gameStatus(state).description,'Threefold repetition.')
})

test('either player can resign; result stops moves and artifacts without changing the board', () => {
  for (const player of ['w','b']) {
    const initial=createGameState()
    const result=dispatchGame(initial,{type:'resign',player})
    assert.equal(result.error,null)
    assert.equal(gameStatus(result.state).title,player==='w'?'Black wins':'White wins')
    assert.equal(gameStatus(result.state).over,true)
    assert.equal(result.state.chess.fen(),initial.chess.fen())
    assert.deepEqual(result.state.round,initial.round)
    assert.ok(dispatchGame(result.state,{type:'skip'}).error)
    assert.equal(moveGame({...result.state,phase:'move'},'e2','e4'),null)
    assert.ok(dispatchGame(result.state,{type:'place',player:'w',cardId:initial.hands.w[0].id,square:'e4'}).error)
    assert.strictEqual(undoGame(result.state).state,initial)
    assert.equal(createGameState().resignedBy,undefined)
  }
})
