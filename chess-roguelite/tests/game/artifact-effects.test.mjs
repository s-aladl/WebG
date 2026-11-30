import test from 'node:test'
import assert from 'node:assert/strict'
import { Chess } from 'chess.js'
import { ARTIFACTS } from '../../src/game/artifacts.ts'
import { createGameState, moveGame, placeArtifact, undoGame, readRound, dispatchGame, legalGameMoves, gameStatus } from '../../src/game/state.ts'
import { candidateMoves, positionKey } from '../../src/game/artifactRules.ts'
function card(id,owner='w',attachedAt=-1) {return {id:`test:${owner}:${id}`,owner,attachedAt,definition:ARTIFACTS.find(a=>a.id===id)}}
function setup(fen) {
  const state=createGameState('effects')
  if(fen){state.chess=new Chess(fen);state.round=readRound(state.chess,0);state.positions=[positionKey(state.chess)]}
  state.hands={w:ARTIFACTS.map(a=>card(a.id)),b:ARTIFACTS.map(a=>card(a.id,'b'))}
  return state
}
function action(state,action){const result=dispatchGame(state,action);assert.equal(result.error,null);return result.state}
function move(state,from,to,promotion){if(state.phase==='artifact')state=action(state,{type:'skip'});const result=moveGame(state,from,to,promotion);assert.ok(result,`${from}-${to}`);return result.state}
function place(state,id,square,player=state.chess.turn()){const result=placeArtifact(state,player,state.hands[player].find(c=>c.definition.id===id).id,square);assert.equal(result.error,null);return result.state}

test('phase enforcement, placement ownership, kings, empty squares, one artifact and skip',()=>{
 const state=setup()
 assert.equal(moveGame(state,'e2','e4'),null)
 assert.match(placeArtifact(state,'b',state.hands.b[0].id,'e4').error,/own turn/)
 assert.match(placeArtifact(state,'w',state.hands.w[0].id,'e2').error,/empty/)
 assert.match(placeArtifact(state,'w',state.hands.w[3].id,'e1').error,/Kings/)
 const placed=place(state,'phoenix-mark','e2')
 assert.equal(placed.phase,'move');assert.equal(placed.completedMoves,0);assert.equal(placed.chess.fen(),state.chess.fen())
 assert.equal(placed.hands.w.length,14)
 assert.match(placeArtifact(placed,'w',placed.hands.w[0].id,'a4').error,/Artifact Phase/)
 assert.match(dispatchGame(action(state,{type:'skip'}),{type:'skip'}).error,/already ended/)
 assert.equal(move(placed,'e2','e4').phase,'artifact')
})
test('mine affects both players and cannot destroy kings',()=>{
 let state=setup();state.artifacts.tiles.e4=card('mine','b')
 const before=state;state=move(state,'e2','e4')
 assert.equal(state.chess.get('e4'),undefined);assert.equal(state.artifacts.tiles.e4,undefined)
 assert.ok(state.actionLog.some(a=>/Mine destroyed/.test(a.message)))
 assert.equal(undoGame(state).state.chess.fen(),before.chess.fen())
 state=setup();state.artifacts.tiles.e4=card('mine');state=move(state,'e2','e4')
 assert.equal(state.chess.get('e4'),undefined);assert.equal(state.artifacts.tiles.e4,undefined)
 state=setup('7k/8/8/8/8/8/P7/K7 w - - 0 1');state.artifacts.tiles.b1=card('mine','b');state=move(state,'a1','b1')
 assert.equal(state.chess.get('b1').type,'k');assert.ok(state.artifacts.tiles.b1)
})
test('walls block destination, sliding paths, pawn double steps and castling, but not knight jumps',()=>{
 let state=setup();state.phase='move';state.artifacts.tiles.e3=card('wall');state.artifacts.tiles.f3=card('wall')
 assert.equal(moveGame(state,'e2','e4'),null)
 assert.equal(moveGame(state,'g1','f3'),null)
 assert.ok(moveGame(state,'g1','h3'))
 state=setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');state.phase='move';state.artifacts.tiles.f1=card('wall')
 assert.equal(moveGame(state,'e1','g1'),null)
 state.artifacts.tiles.a3=card('wall')
 assert.equal(moveGame(state,'a1','a4'),null)
 assert.ok(moveGame(state,'e1','c1'))
})
test('trap freezes until round expiry; wall expiry and undo restore temporary state',()=>{
 let state=setup();state.artifacts.tiles.e4=card('freeze','b');state.artifacts.tiles.a4=card('wall')
 state=move(state,'e2','e4');assert.equal(state.frozen.e4,1);assert.equal(state.artifacts.tiles.e4,undefined)
 state=move(state,'e7','e5');state=action(state,{type:'skip'})
 assert.deepEqual(legalGameMoves(state,'e4'),[])
 state=move(state,'g1','f3');state=move(state,'b8','c6');state=move(state,'f1','c4')
 const before=state;state=move(state,'g8','f6')
 assert.deepEqual(state.frozen,{});assert.equal(state.artifacts.tiles.a4,undefined);assert.equal(state.round.currentRound,2)
 const undone=undoGame(state).state
 assert.equal(undone.frozen.e4,1);assert.ok(undone.artifacts.tiles.a4)
 assert.equal(before.chess.fen(),undone.chess.fen())
})
test('phoenix prevents capture, keeps attacker in place, spends the turn and consumes mark',()=>{
 let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
 state.artifacts.pieces.d5=card('phoenix-mark','b')
 state=move(state,'e4','d5')
 assert.equal(state.chess.get('e4').type,'p');assert.equal(state.chess.get('d5').color,'b')
 assert.equal(state.artifacts.pieces.d5,undefined);assert.equal(state.chess.turn(),'b');assert.equal(state.completedMoves,1)
 assert.equal(state.pieceOrigins.e4,undefined)
})
test('phoenix capture is disallowed if prevention would leave attacking king in check',()=>{
 const state=setup('7k/8/8/8/8/8/r7/K7 w - - 0 1');state.phase='move';state.artifacts.pieces.a2=card('phoenix-mark','b')
 assert.equal(state.chess.isCheck(),true)
 assert.equal(moveGame(state,'b1','a1'),null)
 // King capture of the checking rook would be legal ordinarily, but Phoenix leaves check unresolved.
 assert.equal(moveGame(state,'a1','a2'),null)
 assert.ok(candidateMoves(state).some(m=>m.from==='a1'&&m.to==='b1'))
})
test('kamikaze destroys the attacker, but a capturing king is immune',()=>{
 let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1');state.artifacts.pieces.d5=card('kamikaze','b');state=move(state,'e4','d5')
 assert.equal(state.chess.get('d5'),undefined);assert.deepEqual(state.artifacts.pieces,{})
 state=setup('7k/8/8/8/8/8/p7/K7 w - - 0 1');state.artifacts.pieces.a2=card('kamikaze','b');state=move(state,'a1','a2')
 assert.equal(state.chess.get('a2').type,'k')
})
test('destruction that exposes the moving king is rejected without mutating state',()=>{
 const state=setup('7k/8/8/8/8/8/KRp4r/8 w - - 0 1');state.phase='move';state.artifacts.pieces.c2=card('kamikaze','b')
 const fen=state.chess.fen()
 assert.equal(moveGame(state,'b2','c2'),null);assert.equal(state.chess.fen(),fen)
})
test('reverse returns a moved bearer without spending artifact phase or restoring captures',()=>{
 let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
 state=place(state,'reverse','e4')
 assert.ok(dispatchGame(state,{type:'reverse',square:'e4'}).error)
 state=move(state,'e4','d5');state=move(state,'h8','g8')
 const before=state
 state=action(state,{type:'reverse',square:'d5'})
 assert.equal(state.chess.get('e4').color,'w');assert.equal(state.chess.get('d5'),undefined)
 assert.equal(state.artifacts.pieces.e4,undefined);assert.equal(state.completedMoves,before.completedMoves)
 assert.equal(state.phase,'artifact');assert.equal(state.chess.turn(),'w')
 assert.strictEqual(undoGame(state).state,before)
})
test('reverse rejects occupied destination, wall, frozen piece and exposed king',()=>{
 let state=setup('7k/8/8/8/8/8/KR5r/8 w - - 0 1')
 state.artifacts.pieces.b2=card('reverse');state.pieceOrigins.b2='b3'
 assert.ok(dispatchGame(state,{type:'reverse',square:'b2'}).error)
 state=setup();state.artifacts.pieces.e2=card('reverse');state.pieceOrigins.e2='e3'
 state.artifacts.tiles.e3=card('wall')
 assert.ok(dispatchGame(state,{type:'reverse',square:'e2'}).error)
 delete state.artifacts.tiles.e3;state.frozen.e2=1
 assert.ok(dispatchGame(state,{type:'reverse',square:'e2'}).error)
 delete state.frozen.e2;state.pieceOrigins.e2='d2'
 assert.ok(dispatchGame(state,{type:'reverse',square:'e2'}).error)
})
test('attachments follow castling and promotion, en passant triggers defender artifacts',()=>{
 let state=setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');state.artifacts.pieces.h1=card('reverse','w',0);state=move(state,'e1','g1')
 assert.ok(state.artifacts.pieces.f1);assert.equal(state.pieceOrigins.f1,'h1')
 state=setup('7k/P7/8/8/8/8/8/7K w - - 0 1');state.artifacts.pieces.a7=card('reverse','w',0);state=move(state,'a7','a8','q')
 assert.ok(state.artifacts.pieces.a8);assert.equal(state.chess.get('a8').type,'q')
 for(const id of ['phoenix-mark','kamikaze']){
   state=setup()
   for(const pair of [['e2','e4'],['a7','a6'],['e4','e5'],['d7','d5']])state=move(state,...pair)
   state.artifacts.pieces.d5=card(id,'b');state=move(state,'e5','d6')
   assert.equal(state.chess.get('d6'),undefined)
   assert.equal(Boolean(state.chess.get('e5')),id==='phoenix-mark')
   assert.equal(Boolean(state.chess.get('d5')),id==='phoenix-mark')
 }
})
test('placement undo, restart, persistent artifacts and initial hands',()=>{
 const initial=setup();const placed=place(initial,'phoenix-mark','e2')
 assert.strictEqual(undoGame(placed).state,initial)
 let state=placed
 for(const pair of [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4'],['g8','f6']])state=move(state,...pair)
 assert.ok(state.artifacts.pieces.e4);assert.equal(state.hands.w.length,3)
 const restarted=createGameState();assert.equal(restarted.phase,'artifact');assert.deepEqual(restarted.artifacts,{tiles:{},pieces:{}});assert.deepEqual(restarted.frozen,{})
 assert.equal(restarted.completedMoves,0);assert.notEqual(restarted.seed,state.seed)
})


test('a destroyed double-stepping pawn leaves no ghost en-passant capture',()=>{
 let state=setup('7k/8/8/8/3p4/8/4P3/K7 w - - 0 1')
 state.artifacts.tiles.e4=card('mine','b')
 state=move(state,'e2','e4')
 assert.equal(state.chess.fen().split(' ')[3],'-')
 assert.equal(candidateMoves(state,'d4').some(m=>m.to==='e3'),false)
})
test('mine landing that exposes the moving king is rejected',()=>{
 const state=setup('7k/8/8/8/8/8/KR5r/8 w - - 0 1');state.phase='move'
 state.artifacts.tiles.c2=card('mine','b')
 assert.equal(moveGame(state,'b2','c2'),null)
 assert.ok(state.artifacts.tiles.c2)
})
test('promotion choices, frozen castling rook, ordinary en passant and reverse rights remain sound',()=>{
 for(const piece of ['q','r','b','n']){
   let state=setup('7k/P7/8/8/8/8/8/7K w - - 0 1')
   state=move(state,'a7','a8',piece);assert.equal(state.chess.get('a8').type,piece)
 }
 let state=setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');state.phase='move';state.frozen.h1=1
 assert.equal(moveGame(state,'e1','g1'),null)
 state=setup()
 for(const pair of [['e2','e4'],['a7','a6'],['e4','e5'],['d7','d5']])state=move(state,...pair)
 state=move(state,'e5','d6');assert.equal(state.chess.get('d5'),undefined);assert.equal(state.chess.get('d6').color,'w')
 state=setup('r3k2r/8/8/8/8/8/7R/R3K3 w Qkq - 0 1')
 state.artifacts.pieces.h2=card('reverse');state.pieceOrigins.h2='h1'
 state=action(state,{type:'reverse',square:'h2'})
 assert.equal(state.chess.fen().split(' ')[2].includes('K'),false)
 assert.equal(state.chess.fen().split(' ')[2].includes('Q'),true)
})


test('phoenix saves a piece from mines of either owner and consumes itself and the mine',()=>{
 for(const owner of ['w','b']){
   let state=setup();state.artifacts.tiles.e4=card('mine',owner);state.artifacts.pieces.e2=card('phoenix-mark')
   state=move(state,'e2','e4')
   assert.equal(state.chess.get('e4').color,'w');assert.equal(state.artifacts.pieces.e4,undefined);assert.equal(state.artifacts.tiles.e4,undefined)
   assert.ok(state.actionLog.some(a=>/prevented death from Mine/.test(a.message)))
   assert.ok(undoGame(state).state.artifacts.pieces.e2)
 }
})
test('phoenix protects a capturing piece from kamikaze; a second lethal effect still kills it',()=>{
 for(const mine of [false,true]){
   let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
   state.artifacts.pieces.e4=card('phoenix-mark');state.artifacts.pieces.d5=card('kamikaze','b')
   if(mine)state.artifacts.tiles.d5=card('mine')
   state=move(state,'e4','d5')
   assert.equal(Boolean(state.chess.get('d5')),!mine)
   assert.deepEqual(state.artifacts.pieces,{})
 }
})
test('reverse activation preserves artifact phase so another card can be played',()=>{
 let state=setup('7k/8/8/8/4P3/8/8/K7 w - - 0 1')
 state.artifacts.pieces.e4=card('reverse');state.pieceOrigins.e4='e2'
 state=action(state,{type:'reverse',square:'e4'})
 assert.equal(state.phase,'artifact');assert.equal(state.artifacts.pieces.e4,undefined)
 state=place(state,'phoenix-mark','e2')
 assert.equal(state.phase,'move');assert.ok(state.artifacts.pieces.e2)
})
test('locked cards survive refresh, fill only unlocked slots, support unlock and undo',()=>{
 let state=createGameState('locks')
 const saved=state.hands.w[0]
 state=action(state,{type:'lock',player:'w',cardId:saved.id})
 const locked=state.hands.w[0]
 const opening=[['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4'],['g8','f6']]
 for(const pair of opening)state=move(state,...pair)
 assert.equal(state.hands.w.length,3);assert.ok(state.hands.w.includes(locked))
 assert.equal(new Set(state.hands.w.map(c=>c.definition.id)).size,3)
 const before=state
 state=action(state,{type:'lock',player:'w',cardId:saved.id})
 assert.equal(state.hands.w.find(c=>c.id===saved.id).locked,false)
 assert.strictEqual(undoGame(state).state,before)
 const allLocked={...state,hands:{...state.hands,w:state.hands.w.map(c=>({...c,locked:true}))}}
 state=allLocked
 for(const pair of [['d2','d3'],['f8','c5'],['c2','c3'],['d7','d6'],['e1','g1'],['e8','g8']])state=move(state,...pair)
 assert.deepEqual(state.hands.w,allLocked.hands.w)
})


test('stasis targets only enemy non-kings and blocks exactly the next enemy turn',()=>{
 let state=setup()
 const id=state.hands.w.find(c=>c.definition.id==='stasis').id
 for(const target of ['e2','e4','e8'])assert.ok(placeArtifact(state,'w',id,target).error)
 state.artifacts.pieces.g8=card('reverse','b')
 state=place(state,'stasis','g8')
 assert.equal(state.phase,'move');assert.equal(state.completedMoves,0)
 assert.ok(state.artifacts.pieces.g8);assert.equal(state.stasis.g8,2)
 const placed=state
 state=move(state,'e2','e4');state=action(state,{type:'skip'})
 assert.deepEqual(legalGameMoves(state,'g8'),[])
 assert.equal(moveGame(state,'g8','f6'),null)
 state=move(state,'e7','e5')
 assert.equal(state.stasis.g8,undefined)
 state=move(state,'g1','f3');state=action(state,{type:'skip'})
 assert.ok(moveGame(state,'g8','f6'))
 assert.equal(undoGame(placed).state.stasis.g8,undefined)
})
test('stasis survives round refresh until the targeted player completes a turn',()=>{
 let state=setup()
 for(const pair of [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4']])state=move(state,...pair)
 state=place(state,'stasis','f3')
 state=move(state,'g8','f6')
 assert.equal(state.round.currentRound,2);assert.ok(state.stasis.f3)
 const before=state
 state=action(state,{type:'skip'});assert.deepEqual(legalGameMoves(state,'f3'),[])
 state=move(state,'d2','d3');assert.equal(state.stasis.f3,undefined)
 assert.ok(undoGame(state).state.stasis.f3)
 assert.equal(createGameState().stasis.f3,undefined)
 assert.ok(before.stasis.f3)
})



test('bomb accepts empty squares and either player pieces but rejects kings, queens and occupied artifact slots',()=>{
 const state=setup();const id=state.hands.w.find(c=>c.definition.id==='bomb').id
 for(const square of ['e4','e2','e7'])assert.equal(placeArtifact(state,'w',id,square).error,null)
 for(const square of ['e1','e8','d1','d8'])assert.match(placeArtifact(state,'w',id,square).error,/king or queen/)
 state.artifacts.tiles.e4=card('mine')
 assert.ok(placeArtifact(state,'w',id,'e4').error)
})
test('bomb waits until round end, destroys occupant, refreshes hands and restores on undo',()=>{
 let state=place(setup(),'bomb','a7')
 for(const pair of [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4']]){
   state=move(state,...pair);assert.ok(state.chess.get('a7'));assert.ok(state.artifacts.tiles.a7)
 }
 state.artifacts.pieces.a7=card('reverse','b');state.stasis.a7=20
 state=move(state,'g8','f6')
 assert.equal(state.chess.get('a7'),undefined);assert.equal(state.artifacts.tiles.a7,undefined)
 assert.equal(state.artifacts.pieces.a7,undefined);assert.equal(state.stasis.a7,undefined)
 assert.equal(state.round.currentRound,2);assert.equal(state.hands.w.length,3)
 const before=undoGame(state).state
 assert.ok(before.chess.get('a7'));assert.ok(before.artifacts.tiles.a7)
 assert.equal(move(before,'g8','f6').chess.fen(),state.chess.fen())
})
test('bomb stays on the tile, can kill a friendly occupant, and Phoenix prevents its explosion death',()=>{
 for(const protectedPiece of [false,true]){
   let state=setup();state.artifacts.tiles.e4=card('bomb')
   if(protectedPiece)state.artifacts.pieces.e2=card('phoenix-mark')
   for(const pair of [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4'],['g8','f6']])state=move(state,...pair)
   assert.equal(Boolean(state.chess.get('e4')),protectedPiece)
   assert.equal(state.artifacts.tiles.e4,undefined);assert.equal(state.artifacts.pieces.e4,undefined)
 }
 let state=place(setup(),'bomb','e2')
 for(const pair of [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4'],['g8','f6']])state=move(state,...pair)
 assert.ok(state.chess.get('e4'));assert.equal(state.artifacts.tiles.e2,undefined)
 assert.ok(state.actionLog.some(a=>/empty square e2/.test(a.message)))
})
test('bombs never destroy kings or queens and unsafe round-end explosions are rejected',()=>{
 for(const [square,type] of [['e1','k'],['d1','q']]){
   let state=setup();state.artifacts.tiles[square]=card('bomb');state.completedMoves=5
   state.chess=new Chess(state.chess.fen().replace(' w ',' b '));state.round=readRound(state.chess,5)
   state=move(state,'e7','e5')
   assert.equal(state.chess.get(square).type,type);assert.equal(state.artifacts.tiles[square],undefined)
 }
 const state=setup('k7/r6p/8/8/8/8/R7/7K b - - 0 1')
 state.completedMoves=5;state.round=readRound(state.chess,5);state.phase='move';state.artifacts.tiles.a7=card('bomb')
 assert.equal(moveGame(state,'h7','h6'),null)
 assert.ok(state.artifacts.tiles.a7);assert.ok(state.chess.get('a7'))
})



test('Mimic links only matching enemy types on mirrored ranks and mirrors either player',()=>{
 let state=setup();const id=state.hands.w.find(c=>c.definition.id==='mimic').id
 for(const square of ['e1','e8','e4'])assert.ok(placeArtifact(state,'w',id,square).error)
 state=place(state,'mimic','b1');assert.equal(state.mimics.length,1);assert.equal(state.phase,'move')
 const linked=state
 state=move(state,'b1','c3')
 assert.equal(state.chess.get('c3').color,'w');assert.equal(state.chess.get('c6').color,'b')
 assert.equal(state.chess.get('b8'),undefined);assert.equal(state.completedMoves,1);assert.equal(state.chess.turn(),'b')
 assert.ok(state.mimics.some(l=>l.a==='c3'&&l.b==='c6'))
 state=move(state,'c6','b4')
 assert.equal(state.chess.get('b5').color,'w');assert.equal(state.chess.get('b4').color,'b');assert.equal(state.completedMoves,2)
 assert.strictEqual(undoGame(undoGame(undoGame(state).state).state).state,linked)
})
test('forced mirror destroys a friendly occupant and ignores freezes, but cannot land on a wall',()=>{
 let state=setup('1n5k/8/2p5/8/8/8/8/KN6 w - - 0 1')
 state=place(state,'mimic','b1');state.frozen.b8=1;state.stasis.b8=2
 const walled={...state,artifacts:{...state.artifacts,tiles:{c6:card('wall','b')}}}
 assert.ok(dispatchGame(walled,{type:'move',from:'b1',to:'c3'}).error)
 state=move(state,'b1','c3')
 assert.equal(state.chess.get('c6').type,'n');assert.equal(state.chess.get('c6').color,'b')
 assert.equal(state.frozen.c6,1);assert.ok(state.stasis.c6)
})
test('Phoenix blocks a forced capture and breaks the Mimic link',()=>{
 let state=setup('1n5k/8/2p5/8/8/8/8/KN6 w - - 0 1')
 state.artifacts.pieces.c6=card('phoenix-mark','b')
 state=place(state,'mimic','b1');state=move(state,'b1','c3')
 assert.equal(state.chess.get('c3').color,'w');assert.equal(state.chess.get('b8').type,'n');assert.equal(state.chess.get('c6').type,'p')
 assert.equal(state.artifacts.pieces.c6,undefined);assert.deepEqual(state.mimics,[])
})
test('Mimic never destroys a king; attempts are rejected atomically',()=>{
 let state=setup('1n6/8/2k5/8/8/8/8/KN6 w - - 0 1')
 state=place(state,'mimic','b1')
 const fen=state.chess.fen()
 assert.equal(moveGame(state,'b1','c3'),null)
 assert.equal(state.chess.fen(),fen);assert.equal(state.mimics.length,1)
})
test('Mimic expires after both sixth-turn movements and undo restores the link',()=>{
 let state=place(setup(),'mimic','b1')
 for(const pair of [['b1','c3'],['e7','e5'],['e2','e4'],['g8','f6'],['g1','f3']])state=move(state,...pair)
 state=move(state,'c6','b4')
 assert.equal(state.chess.get('b5').type,'n');assert.equal(state.chess.get('b4').type,'n')
 assert.equal(state.completedMoves,6);assert.equal(state.round.currentRound,2);assert.deepEqual(state.mimics,[])
 assert.equal(undoGame(state).state.mimics.length,1)
})
test('Phoenix breaking Mimic during a mine landing stops the mirrored follow-up',()=>{
 let state=setup();state.artifacts.pieces.b1=card('phoenix-mark');state.artifacts.tiles.c3=card('mine')
 state=place(state,'mimic','b1');state=move(state,'b1','c3')
 assert.equal(state.chess.get('c3').type,'n');assert.equal(state.chess.get('b8').type,'n')
 assert.deepEqual(state.mimics,[])
})


test('a normal capture by a linked piece still mirrors, and forced landings trigger mines',()=>{
 let state=setup('1r5k/8/8/8/8/8/8/bR5K w - - 0 1')
 state=place(state,'mimic','b1');state=move(state,'b1','a1')
 assert.equal(state.chess.get('a8').type,'r');assert.equal(state.mimics.length,1)
 state=setup('1n5k/8/8/8/8/2p5/8/KN6 w - - 0 1')
 state=place(state,'mimic','b1');state.artifacts.tiles.c6=card('mine')
 state=move(state,'b1','c3')
 assert.equal(state.chess.get('c3').type,'n');assert.equal(state.chess.get('c6'),undefined)
 assert.deepEqual(state.mimics,[]);assert.equal(state.artifacts.tiles.c6,undefined)
})
test('Reverse mirrors a linked bearer without spending a chess turn',()=>{
 let state=setup();state.artifacts.pieces.b1=card('reverse','w',0)
 state=place(state,'mimic','b1');state=move(state,'b1','c3');state=move(state,'e7','e5')
 const count=state.completedMoves
 state=action(state,{type:'reverse',square:'c3'})
 assert.equal(state.chess.get('b1').type,'n');assert.equal(state.chess.get('b8').type,'n')
 assert.equal(state.completedMoves,count);assert.equal(state.phase,'artifact')
 assert.ok(state.mimics.some(link=>link.a==='b1'&&link.b==='b8'))
})
test('Mimic follows a castling rook and mirrors pawn promotion',()=>{
 let state=setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
 state=place(state,'mimic','h1');state=move(state,'e1','g1')
 assert.equal(state.chess.get('g1').type,'k');assert.equal(state.chess.get('f1').type,'r');assert.equal(state.chess.get('f8').type,'r')
 assert.equal(state.completedMoves,1)
 state=setup('7k/P7/8/8/8/8/p7/7K w - - 0 1')
 state=place(state,'mimic','a7');state=move(state,'a7','a8','n')
 assert.equal(state.chess.get('a8').type,'n');assert.equal(state.chess.get('a1').type,'n')
})



test('neither player can initiate a Mimic move that leaves their own king checked after mirroring',()=>{
 const cases=[
  ['1n5k/8/8/8/1K6/8/8/1N6 w - - 0 1','b1','c3','d2'],
  ['1n6/8/8/1k6/8/8/8/1N5K b - - 0 1','b8','c6','d7'],
 ]
 for(const [fen,from,unsafe,safe] of cases){
   let state=place(setup(fen),'mimic',from)
   const original=state.chess.fen()
   assert.ok(state.chess.moves({square:from,verbose:true}).some(m=>m.to===unsafe))
   assert.equal(moveGame(state,from,unsafe),null)
   assert.equal(legalGameMoves(state,from).some(m=>m.to===unsafe),false)
   assert.equal(state.chess.fen(),original)
   assert.equal(state.mimics.length,1)
   assert.ok(moveGame(state,from,safe))
 }
})
test('Reverse cannot mirror an enemy piece into check against its own king',()=>{
 const state=setup('7k/8/K1n5/8/8/2N5/8/8 w - - 0 1')
 state.artifacts.pieces.c3=card('reverse');state.pieceOrigins.c3='b1'
 state.mimics=[{id:'linked',owner:'w',a:'c3',b:'c6'}]
 const fen=state.chess.fen()
 assert.ok(dispatchGame(state,{type:'reverse',square:'c3'}).error)
 assert.equal(state.chess.fen(),fen)
 assert.ok(state.artifacts.pieces.c3)
})


test('Hunger survives ordinary movement and upgrades a pawn after a successful capture',()=>{
 let state=place(setup(),'hunger','e2')
 state=move(state,'e2','e4');assert.equal(state.chess.get('e4').type,'p');assert.equal(state.artifacts.pieces.e4.definition.id,'hunger')
 state=move(state,'d7','d5');state=action(state,{type:'skip'})
 const before=state
 state=move(state,'e4','d5')
 assert.ok(['n','b','r'].includes(state.chess.get('d5').type));assert.equal(state.artifacts.pieces.d5,undefined)
 assert.ok(state.actionLog.some(a=>/Hunger fed/.test(a.message)))
 assert.strictEqual(undoGame(state).state,before)
 assert.equal(move(before,'e4','d5').chess.get('d5').type,state.chess.get('d5').type)
})
test('Hunger promotes knights, bishops and rooks to queens; kings, queens and enemies cannot receive it',()=>{
 for(const [fen,from,to] of [
  ['7k/8/8/3p4/8/2N5/8/K7 w - - 0 1','c3','d5'],
  ['7k/8/8/3p4/2B5/8/8/K7 w - - 0 1','c4','d5'],
  ['7k/8/8/3p4/3R4/8/8/K7 w - - 0 1','d4','d5'],
 ]){
  let state=place(setup(fen),'hunger',from);state=move(state,from,to)
  assert.equal(state.chess.get(to).type,'q');assert.equal(state.artifacts.pieces[to],undefined)
 }
 const state=setup(),id=state.hands.w.find(c=>c.definition.id==='hunger').id
 for(const square of ['e1','d1','e7','e4'])assert.ok(placeArtifact(state,'w',id,square).error)
})
test('Phoenix-blocked captures do not feed Hunger and a dead bearer cannot upgrade',()=>{
 for(const defense of ['phoenix-mark','kamikaze']){
  let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1');state.artifacts.pieces.d5=card(defense,'b')
  state=place(state,'hunger','e4');state=move(state,'e4','d5')
  assert.equal(state.actionLog.some(a=>/Hunger fed/.test(a.message)),false)
  if(defense==='phoenix-mark'){assert.equal(state.chess.get('e4').type,'p');assert.ok(state.artifacts.pieces.e4)}
  else assert.equal(state.chess.get('d5'),undefined)
 }
})
test('Hunger feeds on en passant, preserves normal promotion and works for Black',()=>{
 let state=place(setup(),'hunger','e2')
 for(const pair of [['e2','e4'],['a7','a6'],['e4','e5'],['d7','d5'],['e5','d6']])state=move(state,...pair)
 assert.ok(['n','b','r'].includes(state.chess.get('d6').type));assert.equal(state.chess.get('d5'),undefined)
 state=place(setup('1r5k/P7/8/8/8/8/8/7K w - - 0 1'),'hunger','a7');state=move(state,'a7','b8','q')
 assert.equal(state.chess.get('b8').type,'q');assert.equal(state.artifacts.pieces.b8,undefined)
 state=place(setup('7k/8/8/8/3r4/3P4/8/K7 b - - 0 1'),'hunger','d4');state=move(state,'d4','d3')
 assert.equal(state.chess.get('d3').type,'q');assert.equal(state.chess.get('d3').color,'b')
})


test('Rescue Flag requires a friendly occupied square, arms on departure and rescues the next friendly capture death',()=>{
 let state=setup();const id=state.hands.w.find(c=>c.definition.id==='rescue-flag').id
 for(const square of ['e4','e7'])assert.ok(placeArtifact(state,'w',id,square).error)
 state=place(state,'rescue-flag','e2');assert.ok(!state.artifacts.tiles.e2.armed)
 state=move(state,'e2','e4');assert.equal(state.artifacts.tiles.e2.armed,true)
 state=move(state,'d7','d5');state=move(state,'a2','a3')
 const before=action(state,{type:'skip'})
 state=move(before,'d5','e4')
 assert.equal(state.chess.get('e2').type,'p');assert.equal(state.chess.get('e2').color,'w')
 assert.equal(state.chess.get('e4').color,'b');assert.equal(state.artifacts.tiles.e2,undefined)
 assert.strictEqual(undoGame(state).state,before)
 assert.equal(move(before,'d5','e4').chess.fen(),state.chess.fen())
})
test('a friendly occupant pauses the flag; the next death after it leaves is rescued',()=>{
 let state=setup('7k/8/8/r7/8/4N3/PP6/7K b - - 0 1')
 state.artifacts.tiles.e3={...card('rescue-flag'),armed:true}
 state=move(state,'a5','a2')
 assert.ok(state.artifacts.tiles.e3);assert.equal(state.chess.get('e3').type,'n')
 state=move(state,'e3','c4');state=move(state,'a2','b2')
 assert.equal(state.chess.get('e3').type,'p');assert.equal(state.artifacts.tiles.e3,undefined)
})
test('enemy landing destroys an armed or unarmed flag before it can rescue',()=>{
 for(const armed of [false,true]){
   let state=setup('7k/8/8/8/8/8/rN6/7K b - - 0 1')
   state.artifacts.tiles.b2={...card('rescue-flag'),armed}
   state=move(state,'a2','b2')
   assert.equal(state.artifacts.tiles.b2,undefined)
   assert.ok(state.actionLog.some(a=>/Enemy arrival destroyed/.test(a.message)))
 }
})
test('Mine rescues a piece after it departs its flag; Phoenix saves it without spending the flag',()=>{
 for(const phoenix of [false,true]){
   let state=setup();state=place(state,'rescue-flag','e2')
   state.artifacts.tiles.e4=card('mine')
   if(phoenix)state.artifacts.pieces.e2=card('phoenix-mark')
   state=move(state,'e2','e4')
   assert.equal(Boolean(state.chess.get('e4')),phoenix)
   assert.equal(Boolean(state.chess.get('e2')),!phoenix)
   assert.equal(Boolean(state.artifacts.tiles.e2),phoenix)
 }
})
test('Rescue Flag revives a captured piece without its attachment; en passant works',()=>{
 let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
 state.artifacts.tiles.a6={...card('rescue-flag','b'),armed:true}
 state.artifacts.pieces.d5=card('reverse','b');state=move(state,'e4','d5')
 assert.equal(state.chess.get('a6').color,'b');assert.equal(state.artifacts.pieces.a6,undefined)
 state=setup();state.artifacts.tiles.a6={...card('rescue-flag','b'),armed:true}
 for(const pair of [['e2','e4'],['a7','a5'],['e4','e5'],['d7','d5'],['e5','d6']])state=move(state,...pair)
 assert.equal(state.chess.get('a6').type,'p');assert.equal(state.chess.get('d5'),undefined)
})
test('Bomb and Kamikaze deaths use Rescue Flag, which persists across rounds',()=>{
 let state=setup();state.artifacts.tiles.a3={...card('rescue-flag'),armed:true};state.artifacts.tiles.b2=card('bomb')
 for(const pair of [['e2','e4'],['e7','e5'],['g1','f3'],['b8','c6'],['f1','c4'],['g8','f6']])state=move(state,...pair)
 assert.equal(state.chess.get('a3').type,'p');assert.equal(state.artifacts.tiles.a3,undefined)
 state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
 state.artifacts.tiles.a3={...card('rescue-flag'),armed:true};state.artifacts.pieces.d5=card('kamikaze','b')
 state=move(state,'e4','d5');assert.equal(state.chess.get('a3').color,'w')
})
test('Reverse and castling departures arm Rescue Flags',()=>{
 let state=setup('7k/8/8/8/4P3/8/8/K7 w - - 0 1')
 state.artifacts.tiles.e4=card('rescue-flag');state.artifacts.pieces.e4=card('reverse');state.pieceOrigins.e4='e2'
 state=action(state,{type:'reverse',square:'e4'});assert.equal(state.artifacts.tiles.e4.armed,true)
 state=setup('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');state.artifacts.tiles.h1=card('rescue-flag')
 state=move(state,'e1','g1');assert.equal(state.artifacts.tiles.h1.armed,true)
})


test('Mimic departures arm both friendly Rescue Flags, and restart clears them',()=>{
 let state=setup();state.artifacts.tiles.b1=card('rescue-flag');state.artifacts.tiles.b8=card('rescue-flag','b')
 state=place(state,'mimic','b1');state=move(state,'b1','c3')
 assert.equal(state.artifacts.tiles.b1.armed,true);assert.equal(state.artifacts.tiles.b8.armed,true)
 assert.deepEqual(createGameState().artifacts.tiles,{})
})
test('a pawn cannot respawn on a back rank; the flag remains armed',()=>{
 let state=setup('7k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
 state.artifacts.tiles.b8={...card('rescue-flag','b'),armed:true}
 state=move(state,'e4','d5')
 assert.equal(state.chess.get('b8'),undefined);assert.ok(state.artifacts.tiles.b8.armed)
})


test('Clear targets either colour, kings and queens, removes all piece effects and preserves square artifacts',()=>{
 for(const square of ['e2','e7','e1','d8']){
   const initial=setup()
   initial.artifacts.pieces[square]=card('phoenix-mark',initial.chess.get(square).color)
   initial.frozen[square]=1;initial.stasis[square]=2
   initial.artifacts.tiles[square]={...card('rescue-flag',initial.chess.get(square).color),armed:true}
   const partner=square==='e2'?'e7':'e2'
   initial.mimics=[{id:'clear-link',owner:'w',a:square,b:partner}]
   const result=place(initial,'clear',square)
   assert.equal(result.chess.fen(),initial.chess.fen())
   assert.equal(result.artifacts.pieces[square],undefined)
   assert.equal(result.frozen[square],undefined);assert.equal(result.stasis[square],undefined)
   assert.deepEqual(result.mimics,[])
   assert.strictEqual(result.artifacts.tiles[square],initial.artifacts.tiles[square])
   assert.equal(result.phase,'move');assert.equal(result.completedMoves,0)
   assert.strictEqual(undoGame(result).state,initial)
 }
})
test('Clear removes only target effects and linked connection, retaining unrelated pieces and links',()=>{
 const initial=setup()
 initial.artifacts.pieces.e2=card('hunger');initial.artifacts.pieces.d2=card('reverse')
 initial.frozen.e2=1;initial.frozen.d2=1;initial.stasis.e7=2
 initial.mimics=[{id:'target-link',owner:'w',a:'e2',b:'e7'},{id:'other-link',owner:'b',a:'d2',b:'d7'}]
 const result=place(initial,'clear','e2')
 assert.equal(result.artifacts.pieces.e2,undefined)
 assert.ok(result.artifacts.pieces.d2);assert.equal(result.frozen.d2,1);assert.equal(result.stasis.e7,2)
 assert.deepEqual(result.mimics,[initial.mimics[1]])
})
test('Clear rejects empty squares, respects phase and turn, and permits a clean piece',()=>{
 const initial=setup(),id=initial.hands.w.find(c=>c.definition.id==='clear').id
 assert.match(placeArtifact(initial,'w',id,'e4').error,/requires a piece/)
 assert.match(placeArtifact(initial,'b',initial.hands.b.find(c=>c.definition.id==='clear').id,'e2').error,/own turn/)
 const result=place(initial,'clear','e2')
 assert.equal(result.hands.w.some(c=>c.id===id),false)
 assert.match(placeArtifact({...initial,phase:'move'},'w',id,'e2').error,/Artifact Phase/)
})
test('Clear can unfreeze the king to provide a legal check response before declaring checkmate',()=>{
 let state=setup('r6k/8/8/8/8/8/7P/K7 w - - 0 1')
 state.frozen.a1=1
 assert.equal(candidateMoves(state).length,0)
 assert.equal(gameStatus(state).over,false)
 state=place(state,'clear','a1')
 assert.ok(moveGame(state,'a1','b1'))
})


test('Castle Seal removes only enemy castling rights for either colour and spends no chess move',()=>{
 for(const player of ['w','b']){
  const initial=setup(`r3k2r/8/8/8/8/8/8/R3K2R ${player} KQkq - 0 1`)
  const id=initial.hands[player].find(c=>c.definition.id==='castle-seal').id
  const state=action(initial,{type:'castle-seal',player,cardId:id})
  assert.equal(state.chess.fen().split(' ')[2],player==='w'?'KQ':'kq')
  assert.equal(state.chess.fen().split(' ')[0],initial.chess.fen().split(' ')[0])
  assert.equal(state.chess.turn(),player);assert.equal(state.completedMoves,0);assert.equal(state.phase,'move')
  assert.deepEqual(state.round,initial.round);assert.equal(state.hands[player].some(c=>c.id===id),false)
  assert.strictEqual(undoGame(state).state,initial)
  assert.ok(state.chess.moves().includes('O-O'));assert.ok(state.chess.moves().includes('O-O-O'))
  const moved=move(state,player==='w'?'a1':'a8',player==='w'?'a2':'a7')
  const enemyReady=action(moved,{type:'skip'})
  assert.equal(enemyReady.chess.moves().includes('O-O'),false)
  assert.equal(enemyReady.chess.moves().includes('O-O-O'),false)
  assert.equal(moveGame(enemyReady,player==='w'?'e8':'e1',player==='w'?'g8':'g1'),null)
 }
})
test('Castle Seal rejects wrong turn, phase, missing cards and targeted placement; restart restores rights',()=>{
 const initial=setup(),id=initial.hands.w.find(c=>c.definition.id==='castle-seal').id
 assert.match(dispatchGame(initial,{type:'castle-seal',player:'b',cardId:initial.hands.b.find(c=>c.definition.id==='castle-seal').id}).error,/own turn/)
 assert.match(dispatchGame({...initial,phase:'move'},{type:'castle-seal',player:'w',cardId:id}).error,/Artifact Phase/)
 assert.ok(dispatchGame(initial,{type:'castle-seal',player:'w',cardId:'missing'}).error)
 assert.match(placeArtifact(initial,'w',id,'e8').error,/instantly/)
 assert.equal(createGameState().chess.fen().split(' ')[2],'KQkq')
})


test('Phase slides through friendly pieces without landing on or removing them, and cannot cross enemies',()=>{
 let state=place(setup(),'phase','a1')
 assert.ok(legalGameMoves(state,'a1').some(m=>m.to==='a4'))
 assert.equal(moveGame(state,'a1','a2'),null)
 state=move(state,'a1','a4')
 assert.equal(state.chess.get('a2').type,'p');assert.equal(state.chess.get('a4').type,'r');assert.ok(state.artifacts.pieces.a4)
 assert.equal(state.chess.turn(),'b');assert.equal(state.completedMoves,1)
 state=setup('7k/8/8/p7/8/P7/P7/R6K w - - 0 1');state=place(state,'phase','a1')
 assert.equal(moveGame(state,'a1','a6'),null)
 state=move(state,'a1','a5');assert.equal(state.chess.get('a5').color,'w');assert.ok(state.chess.get('a2'));assert.ok(state.chess.get('a3'))
})
test('Phase supports bishops, own king traversal and pawns but does not bypass walls',()=>{
 let state=place(setup(),'phase','c1');state=move(state,'c1','g5')
 assert.equal(state.chess.get('d2').type,'p');assert.equal(state.chess.get('g5').type,'b')
 state=setup('7k/8/8/8/8/4N3/4P3/K7 w - - 0 1');state=place(state,'phase','e2');state=move(state,'e2','e4')
 assert.equal(state.chess.get('e3').type,'n');assert.equal(state.chess.get('e4').type,'p');assert.equal(state.chess.fen().split(' ')[3],'-')
 state=setup('7k/8/8/8/8/8/8/RK6 w - - 0 1');state=place(state,'phase','a1');state=move(state,'a1','d1')
 assert.equal(state.chess.get('b1').type,'k');assert.equal(state.chess.get('d1').type,'r')
 state=place(setup(),'phase','a1');state.artifacts.tiles.a3=card('wall','b')
 assert.equal(moveGame(state,'a1','a4'),null)
})
test('Phase cannot leave its king in check or target kings, enemies or occupied attachment slots',()=>{
 let state=setup('r6k/8/8/8/8/8/RN6/K7 w - - 0 1')
 state=place(state,'phase','a2')
 assert.equal(moveGame(state,'a2','c2'),null)
 state=setup();const id=state.hands.w.find(c=>c.definition.id==='phase').id
 for(const square of ['e1','e7','e4'])assert.ok(placeArtifact(state,'w',id,square).error)
 state.artifacts.pieces.a1=card('hunger')
 assert.match(placeArtifact(state,'w',id,'a1').error,/already carries/)
})
test('Phase expires at round end and undo restores it; Clear removes it early',()=>{
 let state=place(setup(),'phase','a1')
 for(const pair of [['a1','a3'],['e7','e5'],['e2','e4'],['b8','c6'],['g1','f3']])state=move(state,...pair)
 assert.ok(state.artifacts.pieces.a3)
 state=move(state,'g8','f6')
 assert.equal(state.artifacts.pieces.a3,undefined);assert.equal(state.round.currentRound,2)
 assert.ok(undoGame(state).state.artifacts.pieces.a3)
 state=setup();state.artifacts.pieces.a1=card('phase');state=place(state,'clear','a1')
 assert.equal(state.artifacts.pieces.a1,undefined)
})


test('Phase attacks cannot be ignored by a king or castling through check',()=>{
 let state=setup('r6k/p7/8/8/8/8/8/K6R w - - 0 1')
 state.artifacts.pieces.a8=card('phase','b')
 assert.equal(gameStatus(state).check,true)
 state=action(state,{type:'skip'})
 assert.equal(moveGame(state,'h1','h2'),null)
 assert.ok(moveGame(state,'a1','b1'))
 state=setup('k4r2/5p2/8/8/8/8/8/4K2R w K - 0 1');state.artifacts.pieces.f8=card('phase','b');state.phase='move'
 assert.equal(moveGame(state,'e1','g1'),null)
})

test('Phase pawn step through a friendly blocker keeps the blocker and creates no en passant capture',()=>{
 let state=setup('4k3/8/8/8/3p4/4N3/4P3/4K3 w - - 0 1')
 state=place(state,'phase','e2');state=move(state,'e2','e4')
 assert.deepEqual(state.chess.get('e3'),{type:'n',color:'w'})
 assert.equal(state.chess.fen().split(' ')[3],'-')
 state=action(state,{type:'skip'})
 assert.ok(candidateMoves(state,'d4').every(m=>!m.isEnPassant()))
 const captured=move(state,'d4','e3')
 assert.deepEqual(captured.chess.get('e3'),{type:'p',color:'b'})
 assert.deepEqual(captured.chess.get('e4'),{type:'p',color:'w'})
})

test('Wall cannot be placed on any square adjacent to either king',()=>{
 const state=setup('8/p7/8/8/3k4/8/7P/4K3 w - - 0 1')
 const wall=state.hands.w.find(c=>c.definition.id==='wall')
 for(const square of ['d1','d2','e2','f2','f1','c3','d3','e3','c5','e5','c4','e4','d5'])
  assert.equal(placeArtifact(state,'w',wall.id,square).error,'Walls cannot be placed next to a king.',square)
 for(const square of ['c1','g2','e6','b4','d6'])assert.equal(placeArtifact(state,'w',wall.id,square).error,null,square)
})

test('Wall can no longer stalemate its own king',()=>{
 const state=setup('8/7q/8/8/8/8/2k5/K7 w - - 0 1')
 const wall=state.hands.w.find(c=>c.definition.id==='wall')
 assert.ok(placeArtifact(state,'w',wall.id,'a2').error)
})

test('a Mimic mirror cannot land on a Wall, so the initiating move is illegal; passing a Wall is still allowed',()=>{
 let state=setup('r3k3/8/8/8/8/8/8/R3K3 w - - 0 1')
 state=place(state,'mimic','a1')
 state.artifacts.tiles.a6=card('wall','b');state.artifacts.tiles.a7=card('wall','b')
 const before=state.chess.fen()
 assert.ok(!candidateMoves(state,'a1').some(m=>m.to==='a3'||m.to==='a2'))
 assert.equal(dispatchGame(state,{type:'move',from:'a1',to:'a3'}).error!==null,true)
 assert.equal(state.chess.fen(),before)
 const passed=move(state,'a1','a4')
 assert.equal(passed.chess.get('a5')?.type,'r');assert.equal(passed.artifacts.tiles.a6.definition.id,'wall')
})
