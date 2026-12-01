# AI

Wildcard Chess has two AIs. Both play only from what their player can see: hidden cards, hidden effects and future random draws stay hidden. Both apply every action through the same rules engine as the browser, so neither can ever break a rule. (In the code, the wildcards are called artifacts.)

| | Alpha-beta search | Neural network |
| --- | --- | --- |
| How it chooses | Looks a few moves ahead and scores positions with a hand-written evaluation | A trained network suggests moves and judges positions; a tree search over possible hidden cards refines its choice |
| Opponent's hidden cards | Ignores them | Guesses them or ignores them, depending on a setting ([below](#the-opponents-cards)) |
| How it got good | Written by hand | Trained by playing against itself |
| Code | `src/ai/alpha-beta/` | `src/ai/network/` |
| In the game | Yes: Computer mode | No: training and evaluation only |

## Alpha-beta search

Negamax alpha-beta search with quiescence over an optimistic visible world.

- **The world it searches.** It rebuilds a game from its own view of the board. The opponent's cards and hidden effects are left out, so it plans as if there were none.
- **The search.** Iterative deepening to a depth of 4 plies (half-moves), plus up to 4 extra plies of captures so it never stops in the middle of an exchange.
- **The evaluation.** 26 features covering material, pawn structure, piece placement, king safety, loose pieces and the cards in play, always symmetric between the two players.
- **Cards.** In the card step it compares skipping, a pending Reverse and the 5 most promising card plays. Gamble is scored as the average over all its possible outcomes.
- **Budget.** 600 search nodes, about 0.1 s per decision on a laptop CPU.

| File | Role |
| --- | --- |
| `world.ts` | Builds the searchable world from the player's private view |
| `search.ts` | The alpha-beta search |
| `features.ts`, `weights.ts` | The evaluation features and their weights |

## Computer mode

You play White; the computer plays Black with the alpha-beta search at 600 nodes, capped at 1.5 s per decision for slow devices (`src/ai/computer/`). It runs in a Web Worker so the page never freezes, and it receives only Black's private view. If a hidden effect makes its chosen move illegal, it simply picks again.

## Neural network

A policy/value network (467,714 parameters) guides Information Set Monte Carlo Tree Search (ISMCTS).

- It searches sampled worlds that agree with everything it can see, in two information-set trees: its own and its opponent's. Neither player's statistics can depend on the other's hidden cards.
- Gamble resolves at the published odds.
- Inference is dependency-free TypeScript (`inference.ts`), about 0.07 ms per position.

### The network

- **Input:** the player's private view: 51 board planes (pieces, own placed cards and effects), own hand and public counters. Black's board is flipped so both players see it the same way. Opponent cards and hidden effects never enter.
- **Output:** a score for every possible action in the position (moves, card plays, Reverse, Skip), however many there are, and a value: the expected result for the player to move, from −1 (loss) to +1 (win).

### How it makes a decision

Each decision runs 128 simulations:

1. **Sample worlds.** It builds 8 complete games that match everything it can see. What it cannot see about the opponent's cards is filled in according to the setting below. Each world gets fresh randomness, so future card deals and Gamble rolls are never the real game's.
2. **Search two trees.** Its own tree is keyed by what it can see, so it cannot react to hidden information. The opponent's tree is keyed by what the opponent can see. Statistics are shared across all 8 worlds, so one choice works for every world it believes possible.
3. **Pick promising actions.** Each step down the tree balances the network's suggestion against what the search has found so far (PUCT, as in AlphaZero). Actions the engine rejects in a world are skipped.
4. **Evaluate.** At each new position, the network scores the actions and judges the position. Checkmates and draws are decided exactly by the engine.
5. **Choose.** It plays the action it explored most.

### The opponent's cards

A setting decides how the search treats the opponent's cards. The network always considers its own cards.

| Setting | Opponent's hand | Opponent's hidden cards on the board | Can the opponent play cards in the search? |
| --- | --- | --- | --- |
| `full` | Guessed: random cards, as many as the opponent holds | Guessed, from how often each card is on the board at that stage of recorded games | Yes |
| `hand` | Guessed | Ignored | Yes |
| `none` | Ignored | Ignored | No: it plans as if the opponent only makes chess moves, like the alpha-beta search |

Network v1 trained with `full`. Network v2 trains with `none`, which played stronger at 128 simulations: guessing the opponent's cards spreads a small search over many card plays the opponent may never make.

| File | Role |
| --- | --- |
| `encoding.ts` | Turns a private view and its actions into network inputs |
| `inference.ts` | Runs the network from a `.wcnet` file |
| `mcts/` | The search: sampled worlds, the two trees, the belief about hidden cards |
| `selfplay.ts` | Plays training games and records them |

## Training

The network learns by playing against itself, in the style of AlphaZero, adapted to hidden cards and random events. Self-play and search run in TypeScript on the real rules engine; the learner runs in PyTorch.

```text
 champion ──► self-play games ──► recorded decisions
    ▲                                    │
    │ promoted if it wins                ▼
 promotion match ◄──── candidate ◄──── learner (PyTorch)
```

Each iteration:

1. **Self-play.** The current champion plays 500 games against itself. Every decision is recorded with what the search preferred.
2. **Learn.** The network trains on the most recent 250,000 decisions to predict two things: the moves the search chose, and who eventually won. Only wins, draws and losses are rewarded; captures and card use are not.
3. **Promotion match.** The new candidate plays the champion on the same deals with colours swapped. It becomes the champion only if it is clearly stronger (a sequential test that needs about a 55% score).

### Network v1 and network v2

| | Network v1 | Network v2 |
| --- | --- | --- |
| Starting point | A network pretrained with PPO, a reinforcement-learning method | Network v1, further trained to imitate the alpha-beta search's moves |
| Opponent's cards during training | Guessed (`full`) | Ignored (`none`) |
| File | `models/network-v1.wcnet` | `models/network-v2.wcnet` |

Both use the same network design, the same 128-simulation search and the same training settings.

### Running it

Training needs Python with PyTorch, kept separate from the game:

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -r training/requirements-cpu.lock.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
npm run ai:loop -- --run ../training-runs/my-run --iterations 3     # train (stops and resumes safely)
npm run ai:dashboard -- --run training-runs/my-run --output training-runs/my-run/dashboard.html
```

Use `.venv/bin/python` on macOS and Linux. Runs are written to `training-runs/`, which is not part of the repository. On a laptop CPU one iteration takes about an hour, almost all of it self-play.

| Setting | Value |
| --- | --- |
| Self-play games per iteration | 500 |
| Simulations per decision | 128, over 8 sampled worlds |
| Training per iteration | 1,000 AdamW steps of 256 decisions (learning rate 3·10⁻⁴) |
| Replay buffer | The latest 250,000 decisions |
| Promotion | Sequential test, 100 to 800 games, about 55% needed |

## Results

<img alt="Trained networks vs alpha-beta search, 400 games each: network v1 won 34, drew 20 and lost 346; network v2 won 108, drew 18 and lost 274." src="images/network-vs-alpha-beta.svg">

Each network played the alpha-beta search 400 times: 200 deals, each played twice with colours swapped, without the random exploration used in training. Both searched with 128 simulations and the `none` setting. Games still going at the 200-turn cap count as draws. The score counts a win as 1 and a draw as ½.

| Network | Score | Elo vs alpha-beta (95% interval) |
| --- | --- | --- |
| Network v1 | 0.11 | −363 (−418 to −314) |
| Network v2 | 0.29 | −153 (−187 to −125) |

Network v2 is about 210 Elo stronger than v1. Most of that comes from imitating the alpha-beta search; self-play added little on top. Given 256 simulations, about the alpha-beta search's own time per move, v2 scores 0.38 (−83 Elo). The alpha-beta search is still the stronger player, so it plays in Computer mode.

To replay the same games with any network and redraw the chart:

```sh
npm run ai:experiments -- --plan scripts/evaluation/plans/network-vs-alpha-beta.json --champion models/network-v2.wcnet --output training-runs/experiments/check-v2
node scripts/reports/comparison-chart.mjs --match "Network v2=training-runs/experiments/check-v2/network-vs-alpha-beta.json"
```
