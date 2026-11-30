import type { Move, PieceSymbol, Square } from 'chess.js'
import type { GameState } from './types.ts'
export type PhaseMove = Move & { phaseMove: true }
export const isPhaseMove = (move: Move): move is PhaseMove => 'phaseMove' in move && move.phaseMove === true

// Only extra moves that cross at least one friendly piece are generated here.
// Normal moves, captures, en passant and castling continue through chess.js.
export function phaseMoves(state: GameState, from?: string): PhaseMove[] {
  const results: PhaseMove[] = []
  for (const [key, artifact] of Object.entries(state.artifacts.pieces)) {
    const square = key as Square, piece = state.chess.get(square)
    if (artifact?.definition.id !== 'phase' || !piece || piece.color !== state.chess.turn() || (from && square !== from)) continue
    const add = (to: Square) => {
      const captured = state.chess.get(to)
      if (captured?.color === piece.color || captured?.type === 'k') return
      const promotions: (PieceSymbol | undefined)[] = piece.type === 'p' && /[18]$/.test(to) ? ['q','r','b','n'] : [undefined]
      for (const promotion of promotions) results.push({ phaseMove: true, from: square, to, color: piece.color, piece: piece.type, captured: captured?.type, promotion,
        flags: captured ? 'c' : 'n', san: `${square}-${to}`, lan: `${square}${to}${promotion ?? ''}`, before: state.chess.fen(), after: '',
        isCapture: () => !!captured, isPromotion: () => !!promotion, isEnPassant: () => false, isKingsideCastle: () => false, isQueensideCastle: () => false,
        isBigPawn: () => piece.type === 'p' && Math.abs(Number(to[1]) - Number(square[1])) === 2,
      })
    }
    const x = square.charCodeAt(0), y = Number(square[1])
    if (piece.type === 'p') {
      const step = piece.color === 'w' ? 1 : -1, start = piece.color === 'w' ? 2 : 7
      const middle = `${square[0]}${y + step}` as Square
      if (y === start && state.chess.get(middle)?.color === piece.color) {
        const to = `${square[0]}${y + 2 * step}` as Square
        if (!state.chess.get(to)) add(to)
      }
      continue
    }
    const straight = [[1,0],[-1,0],[0,1],[0,-1]], diagonal = [[1,1],[1,-1],[-1,1],[-1,-1]]
    const directions = piece.type === 'r' ? straight : piece.type === 'b' ? diagonal : piece.type === 'q' ? [...straight,...diagonal] : []
    for (const [dx,dy] of directions) {
      let crossedFriendly = false
      for (let distance=1;distance<=7;distance++) {
        const file=x+dx*distance, rank=y+dy*distance
        if(file<97||file>104||rank<1||rank>8)break
        const to=`${String.fromCharCode(file)}${rank}` as Square
        const occupant=state.chess.get(to)
        if(occupant?.color===piece.color){crossedFriendly=true;continue}
        if(crossedFriendly)add(to)
        if(occupant)break
      }
    }
  }
  return results
}

// Extra checking rays created by passing through the attacker's own blockers.
export function phaseAttacksKing(chess: GameState['chess'], artifacts: GameState['artifacts'], color: 'w' | 'b') {
  for (const [key, artifact] of Object.entries(artifacts.pieces)) {
    const from=key as Square, piece=chess.get(from)
    if(artifact?.definition.id!=='phase'||!piece||piece.color===color||!['r','b','q'].includes(piece.type))continue
    const straight=[[1,0],[-1,0],[0,1],[0,-1]],diagonal=[[1,1],[1,-1],[-1,1],[-1,-1]]
    const directions=piece.type==='r'?straight:piece.type==='b'?diagonal:[...straight,...diagonal]
    for(const [dx,dy] of directions){
      let crossed=false
      for(let distance=1;distance<=7;distance++){
        const x=from.charCodeAt(0)+dx*distance,y=Number(from[1])+dy*distance
        if(x<97||x>104||y<1||y>8)break
        const square=`${String.fromCharCode(x)}${y}` as Square
        if(artifacts.tiles[square]?.definition.id==='wall')break
        const target=chess.get(square)
        if(!target)continue
        if(target.color===piece.color){crossed=true;continue}
        if(crossed&&target.type==='k'&&target.color===color)return true
        break
      }
    }
  }
  return false
}
