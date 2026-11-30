import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { gambleOutcome } from '../../src/game/gamble.ts'
import { ARTIFACTS, artifactRoll } from '../../src/game/artifacts.ts'
import { createGameState, placeArtifact, undoGame } from '../../src/game/state.ts'
function setup(rollType) {
  let seed
  for(let i=0;i<1000;i++) {
    const value=artifactRoll(`gamble-${i}:gamble:test-gamble`)
    if(rollType(value)){seed=`gamble-${i}`;break}
  }
  assert.ok(seed)
  const state=createGameState(seed)
  state.hands.w=[{id:'test-gamble',owner:'w',definition:ARTIFACTS.find(a=>a.id==='gamble')}]
  return state
}
test('exact probability bands and pawn non-queen upgrades',()=>{
  assert.equal(gambleOutcome('p',0),null)
  assert.equal(gambleOutcome('p',.599999),null)
  assert.equal(gambleOutcome('p',.6),'n')
  assert.equal(gambleOutcome('p',.75),'b')
  assert.equal(gambleOutcome('p',.9),'r')
  assert.equal(gambleOutcome('p',.95),'q')
  for(const piece of ['n','b','r']){
    assert.equal(gambleOutcome(piece,.699999),null)
    assert.equal(gambleOutcome(piece,.7),'q')
  }
  assert.throws(()=>gambleOutcome('k',0))
  assert.throws(()=>gambleOutcome('q',0))
})
test('Gamble spends card phase, preserves chess turn and replays identically after undo',()=>{
  for(const condition of [r=>r<.6,r=>r>=.6&&r<.95,r=>r>=.95]){
    const initial=setup(condition)
    const result=placeArtifact(initial,'w','test-gamble','e2')
    assert.equal(result.error,null)
    const expected=gambleOutcome('p',artifactRoll(`${initial.seed}:gamble:test-gamble`))
    assert.equal(result.state.chess.get('e2')?.type,expected??undefined)
    assert.equal(result.state.completedMoves,0)
    assert.equal(result.state.chess.turn(),'w')
    assert.equal(result.state.phase,'move')
    assert.equal(result.state.hands.w.length,0)
    assert.strictEqual(undoGame(result.state).state,initial)
    assert.equal(placeArtifact(initial,'w','test-gamble','e2').state.chess.fen(),result.state.chess.fen())
  }
})
test('Gamble rejects enemy pieces, kings, queens and unsafe deletions; Phoenix saves deletion',()=>{
  let state=setup(r=>r<.6)
  for(const square of ['e1','d1','e7','e4'])assert.ok(placeArtifact(state,'w','test-gamble',square).error)
  state.artifacts.pieces.e2={id:'mark',owner:'w',attachedAt:0,definition:ARTIFACTS.find(a=>a.id==='phoenix-mark')}
  let result=placeArtifact(state,'w','test-gamble','e2')
  assert.equal(result.error,null)
  assert.equal(result.state.chess.get('e2').type,'p')
  assert.equal(result.state.artifacts.pieces.e2,undefined)
  state=setup(r=>r<.6)
  state.chess=new Chess('7k/8/8/8/8/8/KR5r/8 w - - 0 1')
  assert.match(placeArtifact(state,'w','test-gamble','b2').error,/king in check/)
  state=setup(r=>r>=.7)
  result=placeArtifact(state,'w','test-gamble','g1')
  assert.equal(result.error,null)
  assert.equal(result.state.chess.get('g1').type,'q')
})

test('Rescue Flag also revives Gamble deletions',()=>{
 const state=setup(r=>r<.6)
 state.artifacts.tiles.a3={id:'flag',owner:'w',attachedAt:0,armed:true,definition:ARTIFACTS.find(a=>a.id==='rescue-flag')}
 const result=placeArtifact(state,'w','test-gamble','e2')
 assert.equal(result.error,null)
 assert.equal(result.state.chess.get('a3').type,'p')
 assert.equal(result.state.chess.get('e2'),undefined)
 assert.equal(result.state.artifacts.tiles.a3,undefined)
 assert.ok(result.state.actionLog.some(a=>/Rescue Flag revived/.test(a.message)))
})
