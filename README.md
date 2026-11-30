# Wildcard Chess

Wildcard Chess is standard chess plus a hand of wildcards: cards that bend the rules, such as mines, walls, bombs, a Phoenix Mark that cheats death, and more. Play a friend on one device, play a friend online, or play the computer.

**Try it: <https://192-18-158-93.sslip.io/>**

Built with React, TypeScript, Vite, chess.js and react-chessboard. The online server is plain Node with no extra dependencies. Everything lives in [`chess-roguelite/`](chess-roguelite/).

## Game modes

| Mode | What it is |
| --- | --- |
| **Local** | Two players share one device. Between turns an opaque "pass the phone" screen hides the next player's cards until they press **Start turn**. |
| **Computer** | You play White against the alpha-beta AI, which plays Black from its own private view in a background Web Worker. |
| **Online** | Each player uses their own device. One player hosts a room and shares the six-character code or the invite link; the game starts when the other joins. Includes a small chat and rematches (colours swap). |

Player names are labels only; blank names get defaults. **Play again** returns to setup with the same mode and names.

## How to play

**A turn.** Every turn starts with a chance to play a wildcard. Play one wildcard and then make one chess move, or just move a piece to skip the card. Either way the move ends your turn. If a wildcard puts the opponent in check, your turn ends immediately. You can never end a turn with your own king in danger.

**Rounds.** Six completed turns (three per player) make a round. Each new round refreshes both hands to three wildcards; the balls above the board count down to the next refresh. Right-click a card (or use **Lock card**) to lock it: locked cards stay in your hand across rounds.

**Playing a wildcard.** Click a card, then a highlighted target. Square wildcards go on empty squares; piece wildcards go on your own piece (never a king) unless the card says otherwise. Hover a badge on the board to read it. If no chess move is possible or the game is drawn, but a wildcard could still change that, an **Accept result** button appears.

**Hidden cards.** You see only your own hand and the wildcards you placed; the opponent's hand shows as card backs. So a highlighted move can occasionally fail because of a wildcard you cannot see.

**Ending.** Matches end on checkmate, draw or resignation. Before declaring checkmate or a draw, the game checks whether a wildcard in hand could still save the position.

### The wildcards

In the code the wildcards are called artifacts (`src/game/artifacts.ts`).

| Wildcard | Type | Rarity | Card text |
| --- | --- | --- | --- |
| Mine | Square | Rare | Destroys the first piece of either player to land here. Kings are immune. |
| Wall | Square | Common | Blocks landing and passage until this round ends. Knights can jump over it. |
| Freeze | Square | Rare | Freezes the first enemy piece to land here until the round ends. |
| Bomb | Square | Epic | Place on an empty square or a piece other than a king or queen. Detonates at round end, destroying the occupant. Kings and queens are immune. |
| Rescue Flag | Square | Epic | Leave this square to raise a lifeline for your next fallen piece. |
| Phoenix Mark | Piece | Legendary | Prevents one death, including captures, mines, and Kamikaze. |
| Kamikaze | Piece | Epic | When captured, destroys the attacker too. Cannot destroy a king. |
| Reverse | Piece | Epic | Stays in hand. Next turn, use it free to send this piece back to its previous square, or it fades. |
| Gamble | Piece | Epic | Fortune demands a sacrifice. It may be yours. |
| Mimic | Piece | Epic | Link your piece to a matching enemy across the ranks. Either move forces its mirror until round end, destroying occupants of either colour. Phoenix protection breaks the link. |
| Hunger | Piece | Epic | Your next successful enemy capture feeds this piece. |
| Stasis | Piece | Rare | Target an enemy non-king piece. Prevent its movement for the next enemy turn. Existing attachments remain. |
| Clear | Piece | Rare | Strip a piece of every lingering effect. |
| Castle Seal | Piece | Rare | Deny your opponent any future castling. |
| Phase | Piece | Rare | Pass through your own pieces until the round ends. |

Gamble on a pawn: destroyed 60%, queen 5%, knight, bishop or rook 35%. On a knight, bishop or rook: destroyed 70%, queen 30%.

## AI

Both AIs play from a player's private view: hidden cards, hidden effects and future random draws stay hidden. Both apply every action through the same rules engine as the browser.

- **Alpha-beta AI** (`src/ai/alpha-beta/`). Negamax with quiescence over an optimistic visible world. It is the strongest AI so far and the only one in the game: Computer mode plays it at 600 nodes.
- **Network AI** (`src/ai/network/`). A policy/value network (467,714 parameters) guides Information Set Monte Carlo Tree Search (ISMCTS), trained by AlphaZero-style self-play reinforcement learning. It is not in the game for now; the training and evaluation scripts use it, and every trained network is kept.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="chess-roguelite/docs/images/ladder-dark.svg">
  <img alt="Ratings of every agent measured: the alpha-beta AI at 600 nodes is strongest, ahead of the 30-node alpha-beta, the heuristic and every network configuration." src="chess-roguelite/docs/images/ladder-light.svg">
</picture>

The network AI works end to end, and every part of it was measured, but it is not yet stronger than the hand-written AIs:

- **Search helps, and ISMCTS beats determinized search** by 78–139 Elo at equal budgets.
- **Self-play improved the network** (+100 Elo head to head over five AlphaZero iterations), but not against outside opponents: it still rates about 525 Elo below the alpha-beta AI.
- **Imitating the alpha-beta AI helped where self-play had not:** about +230 Elo against the heuristic on the same deals.

The [AI guide](chess-roguelite/docs/ai.md) has both AIs in detail, the training pipeline, every measured result and the commands to reproduce them.

## Repository layout

```text
chess-roguelite/
  src/                  the game (browser) and everything it shares with Node
    main.tsx, App.tsx   entry point and mode routing
    session.ts          match setup, room codes and invite links
    game/               the rules engine: state, actions, wildcards (artifacts), phases, rounds, visibility
    simulation/         headless matches, private observations, baseline agents
    ai/
      computer/         Computer mode in the browser: settings, Web Worker, turn logic
      alpha-beta/       the alpha-beta search AI (the Computer opponent)
      network/          the trained network AI: encoding, inference, self-play, mcts/
      match.ts          agent specs and the headless match runner
    online/             rooms, the per-player view protocol, rate limiting, the browser client
    ui/                 React screens and components: setup/, match/, board/, online/
  server/               online-server.mjs: the game server for Online mode
  models/               trained network files kept in Git (the best self-play network, belief prior)
  scripts/              Node command-line tools (run through npm scripts)
    training/           self-play, promotion gate, teacher games, belief prior, Python launcher
    evaluation/         arena, benchmark pool, experiment plans, tactics suite, ratings
    reports/            training dashboard and chart generation
    benchmarks/         engine speed and behaviour fingerprint; network inference speed
    lib/                shared helpers: worker pool, replay files, Elo statistics
  training/             the PyTorch learner and AlphaZero loop (training-only Python)
  tests/                suites grouped by game, simulation, ai, online and ui
  docs/                 ai.md and its charts
  deploy/oracle/        one-command deployment to an Oracle Cloud VM (Docker + Caddy)
  Dockerfile            production image of the game server
```

`chess-roguelite/training-runs/` (ignored by Git) holds the AI training runs: every trained network, checkpoint and evaluation report.

## Commands

Run inside `chess-roguelite/` (Node 22.18 or newer).

```sh
npm install
npm run dev          # the app at http://localhost:5173 (Local and Computer modes)
npm run online       # build, then serve the app with Online mode at http://localhost:8787
npm test             # all test suites
npm run test:python  # training package (needs .venv, see docs/ai.md)
npm run lint
npm run typecheck
npm run build
npm run benchmark    # engine speed and behaviour fingerprint
```

## Documentation

| Document | Covers |
| --- | --- |
| This README | What the game is, how to play, layout, commands |
| [chess-roguelite/docs/ai.md](chess-roguelite/docs/ai.md) | Both AIs, Computer mode, the AlphaZero training pipeline, every measured result |
