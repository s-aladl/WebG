# AI

Wildcard Chess has two AIs in `src/ai/` (the wildcard cards are called artifacts here, as in the code). Both are TypeScript, both run in the browser and in Node from a player's private observation only, and both apply every action through the authoritative engine.

| Folder | What it is |
| --- | --- |
| `src/ai/alpha-beta/` | **Alpha-beta AI**: a negamax search with quiescence over an optimistic visible world. The strongest AI measured. It is the Computer-mode opponent and the benchmark for the network. |
| `src/ai/network/` | **Network AI**: a policy/value neural network guiding Information Set Monte Carlo Tree Search (ISMCTS), trained by AlphaZero-style self-play ([Training](#training)). It is not part of the game for now; the training and evaluation scripts use it. |
| `src/ai/computer/` | Computer mode in the browser: the opponent's settings, the Web Worker and the turn logic. It uses the alpha-beta AI only. |
| `src/ai/match.ts` | Agent specifications (`search:…`, `mcts:…`, `net`, `heuristic`, `random`) and the headless match runner shared by the arena, training and tests. |
| `models/` (project root) | Trained network files kept in the repository: `az-v1-champion-0003.wcnet` (the best self-play network, formerly Computer mode's Easy level) and `belief-prior.json`. Every other trained network is in `training-runs/` (listed under [Files](#files)). |

## Alpha-beta AI

Files in `src/ai/alpha-beta/`:

| File | Role |
| --- | --- |
| `world.ts` | `searchWorld(observation)`: a synthetic state from the private observation. Opponent cards and hidden effects are absent (optimistic). |
| `search.ts` | `createSearchAgent(settings)`: negamax alpha-beta with iterative deepening (depth ≤ 4) and quiescence (≤ 4 plies). |
| `features.ts`, `weights.ts` | 26 antisymmetric evaluation features, `DEFAULT_WEIGHTS` and `TRAINED_WEIGHTS` (equal: no refitted weights ever beat the defaults). |

In the Artifact Phase it scores Skip, Reverse and the top 5 card plays ranked by a heuristic prior (25 cp per unit). Gamble is scored as an exact expectation. Default budget: 600 nodes, about 106 ms per decision. Spec: `search:nodes=600,depth=4,quiescence=4,cards=5,prior=25,ms=0`. An outcome-regression trainer for its weights was tried and removed: its two generations were rejected by its gate (run data in `training-runs/eval-v1`).

## Computer mode

You play White and the computer plays Black. The computer is the alpha-beta AI at 600 nodes with a 1.5 s wall-clock cap for slow devices (`src/ai/computer/settings.ts`). It is the original Computer opponent, and there is no difficulty choice.

- `turn.ts` builds the computer's private observation and accepts its choice through the exact catalogue. It retries hidden-effect rejections and falls back to Skip or the first legal action, so play never stalls.
- `client.ts` runs the search in a Web Worker (`worker.ts`), so it never blocks the page. Without worker support it runs the same search in-thread.
- The browser bundle contains no network code or model file. `tests/ai/computer.test.mjs` checks that `src/ai/computer/` never imports the network AI.

### Former difficulty levels

From 2026-11-29 to 2026-11-30 Computer mode offered three levels: Easy was the network AI (ISMCTS, 128 simulations, `belief=none`), Medium the alpha-beta AI at 30 nodes, and Hard the alpha-beta AI at 600 nodes. They were removed to keep the game on the alpha-beta AI for now. Their calibration (`training-runs/experiments/cal-v1`; 25 held-out seed pairs, 50 games, per match; no wall-clock caps) is kept for future difficulty work:

| Match | W–D–L (capped) | Score (95% interval) | Elo |
| --- | --- | --- | --- |
| Alpha-beta 30 nodes vs heuristic | 25–4–20 (1) | 0.550 (0.430–0.660) | +35 |
| Network ISMCTS vs heuristic | 6–7–32 (5) | 0.240 (0.150–0.330) | −200 |
| Alpha-beta 30 nodes vs network ISMCTS | 43–4–2 (1) | 0.910 (0.840–0.970) | +402 |
| Alpha-beta 600 nodes vs 30 nodes | 43–2–5 (0) | 0.880 (0.800–0.950) | +346 |

Putting the network back in the browser needs no inference library. On one CPU thread the hand-written forward pass takes 0.07 ms per position, against 0.14 ms for ONNX Runtime and 0.37 ms for PyTorch ([Inference](#inference)). Search evaluates one position at a time, so batching would not help.

## Network AI

### Architecture

Files in `src/ai/network/`:

| File | Role |
| --- | --- |
| `encoding.ts` | Feature version 1: the 3,337-feature observation vector and 39-feature action vectors the original PPO network was trained on (ported from its Python encoder; parity is tested). Compact 7-byte action records for replay files. |
| `inference.ts` | Dependency-free inference of the policy/value network from a `.wcnet` file. |
| `mcts/determinize.ts` | Sampled worlds (determinizations) from a private observation and a belief prior. |
| `mcts/beliefPrior.ts` | The hidden-artifact prior: fitting and validation. The fitted table is `models/belief-prior.json`. |
| `mcts/keys.ts` | Information-set keys (public, private and full). |
| `mcts/ismcts.ts` | The search: multiple-observer ISMCTS with PUCT; PIMC mode for comparison. |
| `mcts/evaluator.ts` | Leaf evaluation through the private-observation allowlist; a uniform evaluator for tests. |
| `mcts/agent.ts` | Agents: ISMCTS (`mcts:…`) and network policy without search (`net`). |
| `selfplay.ts` | One self-play game producing training samples; teacher games for distillation. |

### The network

The architecture is the original PPO `PolicyValueNet`, 467,714 parameters at width 128. Training continues from its weights.

```text
state  s   = tanh(W2 · tanh(W1 · x + b1) + b2)                  x: 3,337 observation features
action e_a = W4 · tanh(W3 · [a ; context(x, a)] + b3) + b4      a: 39 action features, 16 context lookups
logit_a    = s·e_a / √128 + w_b·e_a + b_b                       one logit per proposal (any number)
value      = tanh(w_v·s + b_v)                                  expected outcome for the player to act
```

- **Observation.** The private observation only, as 51 board planes, own hand slots and public counters:
  - own and enemy pieces;
  - own tiles and attachments with their states;
  - own Freeze, Stasis and Mimic effects, and previous squares.

  Black's ranks are flipped. Opponent cards, hidden effects, seeds and history never enter.
- **Action.** Kind, from/to/target coordinates, promotion, hand slot and card type. Opaque IDs are never features.
- **Context.** Sixteen features the model derives itself: mover and target piece types, occupancy, enemy material and promotion gain.
- **Variable proposals.** The policy scores whatever proposals the position has (moves, card plays on any square, Reverse, Skip). There is no fixed action space and padding is masked.

Inference rewrites the same function two exact ways. The observation is sparse (about 46 of 3,337 inputs are non-zero), so the first layer sums only those columns. The action head is linear after its hidden layer, so `logit = h_a · u + c` with `u` computed once per position. Hidden action activations are cached by exact input bits (98.7% hit rate in search, bit-identical results).

### How a decision is made

The searcher has a private observation and a list of visible proposals (minus any the engine already rejected). One search runs a fixed number of simulations (128 by default).

1. **Sample worlds.** A world is a complete hypothetical game state consistent with the observation: the searcher's view of it equals the observation exactly (tested). It holds the observed board, the searcher's own cards and effects, and samples for everything hidden:
   - the opponent's hand: as many distinct cards as the observed hand size, uniformly, as hands are dealt;
   - with the `full` belief, hidden opponent board artifacts: Mine, Freeze, Bomb, Wall, Rescue Flag, Phoenix Mark, Kamikaze, Hunger and Phase. Counts are drawn from a prior by round and opponent hand size, on squares the engine's placement rules allow. A sample that would change the searcher's observed check status is dropped; an observed check with no visible attacker is explained by a hidden Phase ray.

   Each world gets a fresh synthetic seed, so future card deals and Hunger upgrades resolve from new random draws by the engine's own rules. The real game's seed is never read. Simulations cycle through 8 worlds; a world in which none of the searcher's proposals is legal contradicts the observation and is resampled.
2. **Descend two trees.** This is multiple-observer ISMCTS (Cowling, Powley and Whitehouse, 2012):
   - **The searcher's tree.** Nodes are the searcher's information sets, keyed by its private observation. Opponent card plays it cannot see lead to the same node, so its statistics never depend on where a hidden Mine was placed.
   - **The opponent's tree.** Nodes are keyed by public observations plus the opponent's own actions in the tree, so the searcher's hidden placements merge for the opponent.

   The player to act selects in its own tree, so neither player's choices can condition on information it does not hold (no leakage). Statistics are shared across worlds, so one choice serves the whole information set (no strategy fusion).
3. **Select (PUCT).** Each action's score is

   Q + c·P·√(availability) / (1 + N)

   - c = 1.5, and P is the network prior renormalized over actions not known to be illegal.
   - Availability counts (ISMCTS) replace the parent count, because actions differ between worlds: hidden walls, frozen pieces, different opponent hands.
   - Unvisited actions start at the node's value minus 0.2·√(visited prior), as in LC0 and KataGo.
   - Legality is lazy: the engine resolves only the action selected. If it is illegal in this world, the action is marked and selection repeats.
4. **Chance and phases.**
   - Gamble is a chance node: the engine's every outcome, weighted by the published odds (`gambleRolls`).
   - A turn's Artifact Phase and Move Phase are separate decisions by the same player.
   - A card play that ends the turn (a check) or a free Reverse is handled by the engine.
   - Values change sign only when control passes to the other player, never per ply (tested across phases and checking cards).
5. **Evaluate.** At a new node the network evaluates the acting player's private observation of the world, built through the shared allowlist, so the other player's hidden samples never enter. The evaluation gives priors over that player's proposals and a value. In check, positions are first adjudicated exactly (an early-exit scan for a legal reply), so mates score −1 at once. Draws, turn caps, checkmate and stalemate use the engine's adjudication, including artifact continuations.
6. **Choose.** The most visited root action, with ties broken by Q, then prior, then ID. In self-play: root Dirichlet noise, and sampling by visit count early on.

Caching never mixes information sets. Engine transitions are cached by exact state object, network outputs by the exact encoded input, and expansions by the acting player's own observation key.

`mode=pimc` is the conventional alternative used in the experiments: an independent perfect-information MCTS per world, with root visits summed. It runs at the same total budget. `belief=none` ignores the opponent's cards in the tree, an optimistic ablation like the alpha-beta AI; `belief=hand` samples hands only.

Agent spec for scripts:

```text
mcts:sims=128,worlds=8,belief=full,mode=ismcts,c=1.5,fpu=0.2,cap=200,ms=0
```

Network files are passed separately with `--focal-network`. `net` is the policy alone, with no search.

### Known limitations

- **No observation history.** Beliefs come from the current observation and a population prior. Bayesian updates from earlier turns (how many cards the opponent spent, which of its own moves were rejected) are not modelled. A rejected proposal is excluded at the root, but sampled worlds are not conditioned on why it was rejected.
- **Opponent model.** The opponent's sampled root information shares statistics across worlds. Its in-tree moves and its own in-tree card plays are distinguished.
- **No repetition history.** The observation has none, as with the alpha-beta AI.
- **Feature version 1.** The encoding has no pending-Reverse flag and no repetition counts. Changing features requires a new feature version and retraining.

## Training

The network AI is trained by self-play reinforcement learning in the style of AlphaGo Zero / AlphaZero, adapted to a game with hidden cards and random events. Self-play, search and inference run in TypeScript on the authoritative rules engine. The learner runs in PyTorch. They exchange two file formats: replay shards and `.wcnet` network files.

```text
 champion.wcnet ──► self-play (Node workers, ISMCTS) ──► replay shards (.wcrb)
       ▲                                                       │
       │ promote if it passes                                  ▼
 promotion gate (paired seeds, GSPRT) ◄── candidate.wcnet ◄── learner (PyTorch, AdamW)
       │
       └──► benchmark vs the opponent pool ──► metrics.jsonl ──► dashboard.html
```

### Setup

Training dependencies are separate from the game's. The browser and server never load Python, PyTorch or ONNX.

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -r training/requirements-cpu.lock.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Use `.venv/bin/python` on macOS and Linux. The lock was tested on Windows with Python 3.14.4, PyTorch 2.15.0+cpu, NumPy 2.5.4, psutil 7.2, ONNX 1.23 and ONNX Runtime 1.32. `training/requirements.txt` gives version ranges for other platforms. For an NVIDIA GPU, install a CUDA build of PyTorch; `device=auto` uses CUDA when it is available. The reference laptop has no CUDA device, so every result here comes from CPU training.

The initial network is the original PPO network (update 1,950, 467,714 parameters), converted once to `training-runs/baselines/ppo-original.wcnet`. The PPO checkpoints and the converter were removed on 2026-11-30; the converted file is the only copy.

### Running

```sh
cd training
python -m alphazero.loop --run ../training-runs/az-v1 --iterations 10          # new run or resume
python -m alphazero.loop --run ../training-runs/az-v1 --iterations 2 --set games=300
python -m alphazero.loop --run ../training-runs/az-v1 --status
npm run ai:dashboard -- --run training-runs/az-v1 --output training-runs/az-v1/dashboard.html
```

From the project folder, `npm run ai:loop -- --run ../training-runs/my-run --iterations 3` runs the same loop with the project's `.venv` (its paths are relative to `training/`).

`--set KEY=VALUE` overrides are stored in `run.json` and persist across resumes. Stopping at any point is safe:

- Self-play writes one shard per task atomically and skips finished shards when it restarts.
- Training restarts from the last learner checkpoint, whose RNG state makes it deterministic.
- The gate result, promotions and metrics are written when each step completes.
- `run.json` records the current iteration and step.

### One iteration

1. **Self-play.** The champion plays `games` games against itself. Each seat runs ISMCTS from its own private observation and sees only its own visible proposals. Self-play adds root Dirichlet noise (`noise` weight, concentration `alpha / actions`) and samples moves in proportion to visits for the first `temperature_turns` completed turns, then plays the most-visited move. Each searched decision records:
   - the acting player's encoded observation (sparse);
   - its proposals as compact actions;
   - the normalized root visit counts;
   - the player, phase and turn.

   At the end of the game, each decision is labelled with the outcome for its player: +1 for a win, 0 for a draw or a turn cap, −1 for a loss. Nothing else is rewarded (captures, material and card use are not).
2. **Belief refit.** The referee counts the opponent's hidden artifacts at every recorded decision (`selfplay/iter-N/belief-prior.json`). The search modelled the opponent with the previous count table and uses this refit from the next step on. It is a population statistic about how the champion uses cards; it carries no information about any particular game.
3. **Training.** The learner continues from its last checkpoint, as in AlphaGo Zero; it is not reset to the champion. It runs `steps` AdamW updates on minibatches drawn uniformly from the most recent `replay_capacity` decisions:

   loss = −Σ π log p + (z − v)²

   - π is the visit distribution and p the masked softmax over the same proposals.
   - z is the outcome and v the tanh value.
   - Weight decay is AdamW's L2 term; gradients are clipped to norm `clip_norm`.

   About 3% of games, chosen by seed, are held out to measure validation loss.
4. **Gate.** The candidate plays the champion on paired seeds, each seed twice with colours swapped, at equal search budgets and without noise. Pairs are played in batches of `gate_batch_pairs`. From `gate_min_pairs` on, a generalized SPRT tests H0: +0 Elo against H1: +35 Elo (a 55% score) with α = β = 0.05, using the observed variance of pair scores (the pentanomial normal approximation). It stops as soon as either hypothesis is accepted.
   - An undecided candidate scoring under 0.5 at `gate_pairs` is rejected.
   - Otherwise, inconclusive results earn more games, up to `gate_max_pairs`.
   - At that cap the candidate is promoted only if it scores at least `promote_score` and the 95% interval lies above 0.5.
5. **Promotion and benchmark.** A promoted candidate becomes the champion. Each new champion is benchmarked against the permanent pool on fixed held-out seeds (`bench-v1`), so champions are compared on identical deals. The pool:
   - random;
   - heuristic;
   - alpha-beta (`search:nodes=600`, the previous AI);
   - the original PPO network (policy only, no search);
   - the first champion and the previous champion, at the same search budget;
   - any `benchmark_networks` (for example another run's champion), at the same search budget.

### Configuration

The table lists the requested starting values, the values used, and why any differ. Every value is a `--set` key.

| Setting | Requested | Used | Why |
| --- | ---: | ---: | --- |
| Network | 467,714-parameter PPO architecture | same (`hidden_size` 128), tanh value output | Weights reused from the original PPO network |
| `games` per iteration | 500 | 500 | |
| `simulations` per decision | 128 | 128 | |
| `workers` | 6 | 10 | Measured: +31% games/s over 6 (Performance, below) |
| `replay_capacity` | 250,000 | 250,000 | |
| `batch_size` | 256 | 256 | |
| optimizer, `learning_rate`, `weight_decay` | AdamW, 3e-4, 1e-4 | same | |
| `steps` per iteration | 1,000 | 1,000 | |
| Value target (`value_mix`) | game outcomes initially | outcome z in every iteration (`value_mix` 0) | q–z mixing (½z + ½q) is implemented and was tested as an ablation; it was not adopted (log below). |
| `c_puct` | 1.5 | 1.5 | |
| `noise` (root Dirichlet weight) | 0.25 | 0.25 | `alpha` 10 / proposals (AlphaZero chess ≈ 0.3 at 30 moves) |
| Evaluation games | 400 | 100 minimum, 400 standard, 800 maximum | GSPRT stops early when the evidence is clear and extends when inconclusive |
| `promote_score` | 55% | 55% (the SPRT's H1, +35 Elo) | |
| `worlds` | | 8 | Sampled determinizations per search |
| `belief` | | full in az-v1, none in az-v2 | `full` samples the opponent hand and hidden board artifacts; `none` also ignores the opponent's card plays inside the tree, which measured stronger at 128 simulations |
| `temperature_turns` | | 16 | 8 moves each sampled by visits |
| `max_turns` | | 200 | Turn cap; capped games score 0 |
| `fpu` | | 0.2 | First-play urgency reduction (KataGo-like) |
| `torch_threads` | | 8 | Self-play and training never overlap |

Playout cap randomization (`full_search`, `fast_sims`) and resignation (`resign_threshold`, with `resign_check` of games played out to measure false resignations) are implemented. Both are off in the reported run.

### Files

A run directory (`training-runs/<run>/`, ignored by Git) holds:

| Path | Contents |
| --- | --- |
| `run.json` | Configuration, current iteration and step, champion history, totals |
| `metrics.jsonl` | One record per iteration: self-play, training, gate and benchmark statistics |
| `selfplay/iter-NNNN/shard-*.wcrb` | Replay shards (a task's games each); `summary.json`; `belief-prior.json` |
| `learner.pt` | Learner weights, AdamW state, step counter and RNG states |
| `candidates/iter-NNNN.wcnet` | Each iteration's candidate, plus its training report (`.json`) |
| `champions/champion-NNNN.wcnet` | Every promoted network (`champion-0000` is the initial one) |
| `gates/iter-NNNN.json`, `bench/*.json` | Gate games with SPRT trace; benchmark games per champion |
| `logs/` | Output of every Node subprocess |

**Trained networks.** Every trained network is kept. Only `models/` is in Git; the rest are local, in `training-runs/`:

| File | What it is |
| --- | --- |
| `models/az-v1-champion-0003.wcnet` | The best self-play network: az-v1's champion-0003, formerly Computer mode's Easy level. Its fitted belief prior is `models/belief-prior.json`. |
| `training-runs/baselines/ppo-original.wcnet` | The original PPO network with a tanh value head: the starting point of az-v1 and the "PPO original" benchmark opponent. `ppo-original-linear.wcnet` is the same network with its original linear value head; `ppo-original.onnx` is its ONNX export for the inference benchmark. |
| `training-runs/az-v1/champions/`, `candidates/`, `learner.pt` | Run az-v1: champions 0000–0003, the five candidates (4 and 5 rejected), and the learner to resume from. |
| `training-runs/az-v2/champions/`, `candidates/`, `learner.pt` | Run az-v2 (paused): champion-0000 (= distilled-ab600) and champion-0001. |
| `training-runs/distill/distilled-ab600.wcnet`, `distilled-ab600-v01.wcnet` | Networks distilled from the alpha-beta AI (value-loss weight 1 and 0.1). |
| `training-runs/ablations/iter-0002-qz05.wcnet`, `learner-iter-0001.pt` | The q–z value-target ablation (tuning log below). |
| `training-runs/eval-v1/` | The rejected evaluation-weight fits for the alpha-beta AI (not networks). |

**Replay shard (`.wcrb`).** The file starts with `WCRB`, a uint32 header length and a JSON header (games, array layout). Little-endian arrays follow, each 8-byte aligned. Per decision a shard stores:

- the game index, player, phase, turn, outcome and root value;
- the observation as sparse (uint16 index, float32 value) pairs;
- the proposals as 7-byte compact actions with the float32 visit distribution.

A decision takes about 600 bytes, so a full 250,000-decision buffer is about 150 MB. Writer: `scripts/lib/replay.mjs`. Reader and validator: `training/alphazero/replay.py`.

**Network file (`.wcnet`).** The file starts with `WCNN`, a uint32 header length and a JSON header (feature schema, hidden size, value activation, tensor table, metadata). The float32 tensors follow, using PyTorch state_dict names and shapes. Readers check the feature version and every tensor size. The network is 1.87 MB.

### Metrics and dashboard

`scripts/reports/dashboard.mjs` turns one or more run directories into a self-contained HTML page (no network access). Several `--run` arguments add a run selector; `--experiments` adds the controlled-experiment table. The page shows:

- relative Elo: a Bradley–Terry fit over every gate and benchmark game, anchored at alpha-beta = 0, with 95% intervals;
- score against each benchmark opponent;
- policy and value loss on training and held-out games;
- per-iteration tables;
- champion history;
- throughput (games/s, simulations/s, network evaluations/s, training samples/s);
- CPU and memory use;
- the configuration.

### Supervised distillation

This is a separate experiment, not part of the AlphaZero loop. It tests whether the network, rather than the search, limits strength. A teacher agent plays itself from private observations (`scripts/training/teacher.mjs`; the default teacher is the alpha-beta AI at 600 nodes). Each decision is written to the same replay format, with:

- the teacher's choice as a one-hot policy target;
- the game outcome as the value target.

The first few turns are random, so openings differ between games. `python -m alphazero.distill` then trains a network on these games with the same AlphaZero loss. It holds out 5% of games, reports top-1 agreement with the teacher, and keeps the checkpoint with the lowest validation loss. The resulting network can be evaluated under ISMCTS like any champion, or used to warm-start a new AlphaZero run (`init_network`).

```sh
npm run ai:teacher -- --games 300 --output training-runs/distill/teacher-ab600
cd training && python -m alphazero.distill --init ../training-runs/az-v1/champions/champion-0003.wcnet --shards ../training-runs/distill/teacher-ab600 --output ../training-runs/distill/distilled.wcnet
```

## Results

All numbers below come from recorded runs in `training-runs/`. Matches use held-out seeds, each played with both colours, without exploration noise; intervals are 95%.

### Ratings of every agent

The network AI works end to end, and every part of it was measured, but it is not yet stronger than the hand-written AIs. One Bradley–Terry fit over all 2,400 experiment games (`npm run ai:experiments` sets exp-v1, cal-v1 and dist-v1, rated with `scripts/evaluation/ratings.mjs`), anchored at the alpha-beta AI. It averages over intransitive results; the paired comparisons further down are more direct.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/ladder-dark.svg">
  <img alt="Ratings of every agent measured, as in the table below." src="images/ladder-light.svg">
</picture>

| Agent | Elo (95% interval) | Games |
| --- | ---: | ---: |
| Alpha-beta, 600 nodes (the Computer opponent) | 0 (anchor) | 750 |
| Alpha-beta, 30 nodes | −279 ± 84 | 150 |
| Heuristic (one-move scorer) | −357 ± 70 | 1,000 |
| Distilled from alpha-beta + ISMCTS, opponent cards ignored | −461 ± 86 | 200 |
| Distilled from alpha-beta (value weight 0.1) + ISMCTS, opponent cards ignored | −505 ± 87 | 200 |
| Self-play champion + ISMCTS, opponent cards ignored | −525 ± 76 | 500 |
| Self-play champion + ISMCTS, opponent hand sampled | −571 ± 102 | 100 |
| Self-play champion + ISMCTS, full hidden-state sampling | −577 ± 76 | 600 |
| Original PPO network + ISMCTS | −646 ± 81 | 400 |
| Original PPO network + PIMC | −707 ± 90 | 300 |
| Self-play champion + PIMC | −710 ± 100 | 200 |
| Self-play champion, no search | −729 ± 282 | 100 |
| Original PPO network, no search | −738 ± 122 | 200 |
| Random | lost every game | 100 |

### Controlled experiments (`exp-v1`)

The controlled experiments share one setup (`scripts/evaluation/plans/exp-v1.json`, results in `training-runs/experiments/exp-v1`):

- 50 held-out seed pairs per match, so 100 games, each seed played with both colours;
- a 200-turn cap, with capped games scored 0.5;
- no exploration noise;
- the same belief prior;
- 128 simulations in 8 sampled worlds for every MCTS agent. PIMC splits the same 128 simulations across its 8 worlds.

"Original" is the original PPO network (`training-runs/baselines/ppo-original.wcnet`); "champion" is champion-0003 after five AlphaZero iterations (`models/az-v1-champion-0003.wcnet`). Scores are for the first-named agent, with 95% bootstrap intervals over seed pairs.

| Configuration | vs heuristic | vs alpha-beta (600 nodes) |
| --- | --- | --- |
| A: original network, no search | 0.090 (0.055–0.125) | 0.020 (0.000–0.050) |
| B: original network + PIMC | 0.130 (0.085–0.180) | 0.025 (0.000–0.055) |
| C0: original network + ISMCTS | 0.160 (0.105–0.220) | 0.040 (0.010–0.080) |
| C: champion + ISMCTS | 0.155 (0.105–0.215) | 0.055 (0.020–0.100) |
| Ablation: champion network, no search | n/a | 0.010 (0.000–0.030) |
| Ablation: champion network + PIMC | n/a | 0.020 (0.005–0.040) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/experiments-heuristic-dark.svg">
  <img alt="Scores against the heuristic, from the table above: A 0.09, B 0.13, C0 0.16 and C 0.155, all far below 0.5." src="images/experiments-heuristic-light.svg">
</picture>

Head to head at equal budgets:

| Comparison | Result | Score |
| --- | --- | --- |
| ISMCTS vs PIMC, original network | 29–47–7, 17 capped | 0.610 (0.565–0.660), +78 Elo |
| ISMCTS vs PIMC, champion network | 44–31–6, 19 capped | 0.690 (0.630–0.750), +139 Elo |
| Reinforcement learning under ISMCTS: champion vs original network | 42–25–14, 19 capped | 0.640 (0.575–0.710), +100 Elo |
| Belief: full hidden-state sampling vs ignoring opponent cards, champion network | 17–29–33, 21 capped | 0.420 (0.355–0.485), −56 Elo |
| Belief: full vs opponent hand only (no hidden board artifacts), champion network | 22–30–23, 25 capped | 0.495 (0.425–0.570), −3 Elo |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/experiments-ablations-dark.svg">
  <img alt="Head-to-head scores, from the table above: reinforcement learning 0.64, ISMCTS vs PIMC 0.69 and 0.61, full belief vs none 0.42, full vs hand 0.495." src="images/experiments-ablations-light.svg">
</picture>

Findings:

- Search improves the network at every step, from no search to PIMC to ISMCTS.
- At an equal budget, ISMCTS beats determinized PIMC clearly with both networks: +78 and +139 Elo. The single shared information-set tree avoids PIMC's strategy fusion and its budget split across worlds.
- Self-play reinforcement learning made the network about 100 Elo stronger head to head (0.640, on experiment seeds independent of training).
- That learning has not yet moved its score against the outside opponents beyond noise. The gains are real but partly specific to its own lineage, which is typical early in self-play.
- **Modelling the opponent's hidden cards costs strength at 128 simulations.** Full belief loses to the `none` ablation (0.420, interval below 0.5). Sampling the hand and hidden board artifacts is sound, and its worlds are tested consistent with the observation. But letting the opponent play cards in the tree spreads a small budget across 30–100 extra options per Artifact Phase, so the search loses depth. The alpha-beta AI also skips cards inside its search. Full and hand-only beliefs play equally (0.495), so the cost lies in modelling the opponent's card plays, not in sampling hidden board artifacts. The former Easy level therefore used `belief=none`. Whether modelling pays off at larger budgets is untested.
- **Imitating the alpha-beta AI made the network much stronger against an outside opponent, but not against the champion.** Two networks distilled from the alpha-beta AI's games ([results below](#distillation-results-dist-v1)) solve 8 of 9 tactics positions under search, where the champion solves 6. On identical deals against the heuristic, the better one scores 0.450 and the champion 0.180: a paired difference of +0.270 (0.175–0.370), about +230 Elo. Head to head the two are even, at 0.495 (0.415–0.575). Self-play had made the champion strong mainly against its own lineage. Training run az-v2 continues self-play from the distilled network.
- The network AI remains far weaker than the alpha-beta AI, which is why Computer mode uses the alpha-beta AI.

### Run `az-v1`

Five iterations, from the original PPO network:

- 2,500 self-play games;
- 447,367 recorded decisions;
- 1,600 gate games;
- 680 benchmark games;
- 5.5 hours on the reference laptop.

The run was stopped after iteration 5 and can be resumed with `--iterations`. Every number below comes from `training-runs/az-v1` (`metrics.jsonl`, `gates/`, `bench/`).

| Iteration | Self-play decisions | Avg turns | Gate score vs champion (games) | Decision | Unseen-games value MSE (always 0) | Hours |
| ---: | ---: | ---: | --- | --- | --- | ---: |
| 1 | 83,506 | 87.1 | 0.635 (100) | promoted: SPRT accepted +35 Elo | n/a | 0.86 |
| 2 | 94,308 | 98.3 | 0.545 (400) | promoted: SPRT accepted +35 Elo | 0.924 (0.703) | 1.74 |
| 3 | 88,669 | 92.5 | 0.568 (200) | promoted: SPRT accepted +35 Elo | 0.749 (0.790) | 0.99 |
| 4 | 90,419 | 94.2 | 0.425 (100) | rejected: SPRT accepted +0 Elo | 0.650 (0.774) | 0.58 |
| 5 | 90,465 | 94.1 | 0.525 (800) | rejected: below 0.55 at the cap | 0.644 (0.799) | 1.36 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/value-generalization-dark.svg">
  <img alt="Value-head error on the next iteration's unseen games, from the table above: 0.924, 0.749, 0.650 and 0.644 for the models after iterations 1 to 4, against 0.703, 0.790, 0.774 and 0.799 for always predicting 0." src="images/value-generalization-light.svg">
</picture>

Each new champion against the benchmark pool, on the same 20 seed pairs (40 games per opponent):

| Champion | random | heuristic | alpha-beta | PPO original (policy only) | champion-0000 | previous champion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0001 | 0.738 | 0.125 | 0.100 | 0.738 | 0.513 | n/a |
| 0002 | 0.763 | 0.163 | 0.075 | 0.688 | 0.588 | 0.488 |
| 0003 | 0.788 | 0.150 | 0.063 | 0.725 | 0.663 | 0.563 |

Bradley–Terry ratings over all 2,280 gate and benchmark games of the run, anchored at alpha-beta = 0, with 95% intervals:

| Agent | Elo |
| --- | --- |
| champion-0000 (the PPO network, start of the run) | −512 ± 124 |
| champion-0001 | −449 ± 117 |
| champion-0002 | −429 ± 116 |
| champion-0003 | −394 ± 117 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/elo-dark.svg">
  <img alt="Champion rating by iteration, from the table above: −512 at iteration 0, −449, −429 and −394 after iterations 1 to 3, unchanged after the rejected iterations 4 and 5; the 95% bands are about ±120." src="images/elo-light.svg">
</picture>

What the run shows:

- **The loop improves the network.** Three candidates passed the SPRT, and champion-0003 scores 0.663 against the starting network on held-out seeds. The value head stopped overfitting once the buffer held more than two iterations of games.
- **The gains are small and partly intransitive.** Against the fixed outside opponents, the heuristic and alpha-beta, the champions' scores did not move beyond noise. The later candidates (iterations 4–5) were not stronger than champion-0003. On the same experiment seeds, ISMCTS scores 0.160 against the heuristic with the original network and 0.155 with champion-0003.
- **The network AI remains far below the hand-written AIs.** Its games against the heuristic are lost by checkmate after about 70 turns, with search reaching about 3 decisions (1.5 turns) deep. The evidence points to the evaluation, not the search: the value head barely beats predicting 0, and a mate in one goes unexplored under the network's priors.

At about 1.1 hours per iteration on the reference laptop, closing a gap of about 400 Elo with this network size needs far more self-play than was run here. Two cheaper routes are a stronger starting network (distillation, next) or a larger budget per decision.

### Distillation results (`dist-v1`)

The teacher, the alpha-beta AI at 600 nodes, played itself after 2 random opening turns. The run was stopped at 320 games: 23,950 decisions, 37 turns per game on average, 309 games ending in checkmate (`training-runs/distill/teacher-ab600-r2`). Two networks were fine-tuned from champion-0003 for 3,000 steps (batch 256, AdamW 3·10⁻⁴), with 5% of games held out. They differ only in the weight of the value loss:

| Network | Value-loss weight | Selected step | Held-out policy cross-entropy | Top-1 agreement with the teacher | Held-out value MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| champion-0003 (start) | n/a | n/a | 3.196 | 19.2% | 1.060 |
| distilled-ab600 | 1 | 500 | 2.328 | 35.0% | 1.019 |
| distilled-ab600-v01 | 0.1 | 2,250 | 2.188 | 41.1% | 1.229 |

Every held-out game was decisive, so always predicting 0 scores a value MSE of exactly 1.0. Neither value head beats that, and longer training made the value worse (1.35 at step 3,000 for distilled-ab600): about 75 positions per game share one outcome, so the value head memorizes games.

Strength, each network searched with ISMCTS (128 simulations, `belief=none`), on 50 held-out seed pairs per match (`scripts/evaluation/plans/dist-v1.json`, results in `training-runs/experiments/dist-v1`):

| Match | W–D–L (capped) | Score (95% interval) | Elo |
| --- | --- | --- | --- |
| distilled-ab600 vs champion-0003 | 34–22–35 (9) | 0.495 (0.415–0.575) | −3 |
| distilled-ab600 vs heuristic | 34–17–44 (5) | 0.450 (0.365–0.540) | −35 |
| distilled-ab600-v01 vs champion-0003 | 21–32–28 (19) | 0.465 (0.400–0.530) | −24 |
| distilled-ab600-v01 vs heuristic | 30–10–58 (2) | 0.360 (0.285–0.430) | −100 |
| champion-0003 vs heuristic, on the distilled-ab600 match's seeds | 9–8–73 (10) | 0.180 (0.125–0.235) | −263 |

On identical deals against the heuristic, distilled-ab600 scores 0.270 more per seed pair than champion-0003 (95% interval 0.175–0.370; `scripts/evaluation/compare-matches.mjs`).

On the tactics suite (`npm run ai:tactics`, results in `training-runs/distill/tactics-*.json`), both distilled networks solve 8 of 9 positions with search at 128 and 512 simulations, including all 5 chess positions. Champion-0003 solves 6, and misses the queen mate and the knight fork at both budgets. The alpha-beta AI solves all 9 at 30 and 600 nodes.

What distillation shows:

- **Strength is intransitive here.** Head to head, the distilled networks and the self-play champion are even. Against the heuristic, an outside opponent, distilled-ab600 is far stronger: about +230 Elo on the same seeds. Self-play had made champion-0003 good against its own lineage, and little else.
- **The policy carried the gain, not the value.** Neither value head beats predicting 0 on the teacher's games. The shorter fine-tune (value weight 1, kept at step 500) played better against both opponents than the longer one, despite agreeing less with the teacher (35% against 41%).
- **Distilled-ab600 is the better starting point by these measures**, so run `az-v2` starts from it (next section). Whether self-play then keeps the outside strength is what that run tests. The network kept in `models/` is still champion-0003.

### Run `az-v2` (paused after iteration 1)

Started on 2026-11-29 and paused the same evening during iteration 2's self-play, with 27 of 125 tasks kept. It tests whether self-play from the distilled network keeps its strength against outside opponents and builds on it. It changes these settings from az-v1, each for a measured reason; everything else is identical:

| Setting | az-v1 | az-v2 | Reason |
| --- | --- | --- | --- |
| `init_network` | the original PPO network | distilled-ab600 | +0.270 per seed pair against the heuristic, and even with champion-0003 head to head (previous section) |
| `belief` (self-play, gate and benchmark) | full | none | Full against none scored 0.420 (0.355–0.485) at 128 simulations (log below) |
| `benchmark_networks` | none | az-v1's champion-0003 | Every new champion also plays az-v1's best network, with the same search |
| `seed` | az | az2 | Fresh self-play and gate seeds. The benchmark seeds (`bench-v1`) are shared, so benchmark results compare across runs. |

```sh
cd training
python -m alphazero.loop --run ../training-runs/az-v2 --iterations 10 --set init_network=training-runs/distill/distilled-ab600.wcnet \
  --set belief=none --set seed=az2 --set torch_threads=8 --set benchmark_networks=training-runs/az-v1/champions/champion-0003.wcnet
```

The same command without the `--set` options resumes the run, with `--iterations` counting from where it stopped. `--status` and the dashboard show live progress.

Results so far. Benchmarks are 20 seed pairs (40 games) per opponent on the shared `bench-v1` seeds:

| Iteration | Gate vs champion (games) | Decision | vs random | vs heuristic | vs alpha-beta | vs PPO original | vs first champion | vs az-v1 champion-0003 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.557 (300) | promoted: SPRT accepted +35 Elo | 0.975 | 0.450 | 0.225 | 0.838 | 0.575 | 0.563 |

On the same seeds, az-v1's champion-0003 scored 0.788, 0.150, 0.063 and 0.725 against the first four opponents. It searched with `belief=full`, so that comparison mixes the network with the search setting. The head-to-head column uses the same search for both.

### Tuning and ablation log

Every entry is a measured result, including negative and inconclusive ones. Matches use paired seeds, so each pair is one seed played twice with colours swapped. Truncated games count 0.5.

| Date | Question | Setup | Result | Decision |
| --- | --- | --- | --- | --- |
| 2026-11-29 | Do the iteration-1 weights generalize, or only fit their own games? | Losses on 3,527 unseen positions from 20 pilot games | PPO original: policy cross-entropy 2.18, value MSE 0.703. Candidate 1: 1.75 and 0.663. Always predicting 0 scores 0.673. | The held-out split (17 games, value 0.72) was too small to trust. The loop now also scores each iteration's unseen new games before training on them. |
| 2026-11-29 | Is ISMCTS prior-limited? | Tactical suite, champion-0001, 128 simulations | Default search misses mate in one: the network gives Qg7# prior 0.005, and first-play urgency never visits it. Prior temperature 2.2 with no FPU reduction finds it (310/400 visits, Q = +1). | Measure playing strength before changing anything |
| 2026-11-29 | Do flatter priors play better? | Champion-0001 with prior temperature 1.6 and no FPU reduction, against the defaults. 24 pairs, 128 simulations. | 16–10–14, 8 capped. Score 0.521, 95% interval 0.41–0.64, +14 Elo | Inconclusive; defaults kept |
| 2026-11-29 | Does the value head generalize? | Champion-0001 scored on the 500 new games it then played (iteration 2), before training on them | Value MSE 0.924 against 0.703 for always predicting 0. Policy KL 0.74 on new games, 0.56 on held-out ones. | The value head is confidently wrong on unseen games: about 190 positions per game share one outcome, so it memorizes games |
| 2026-11-29 | Value target: outcome z, or ½z + ½q (root search value)? | Two candidates from the same learner snapshot, buffer and minibatch RNG (`alphazero.ablate`). Each played champion-0001 on the gate's first 50 seed pairs. | Unseen-game value MSE (always 0: 0.673): z-only 0.620, q–z 0.571. Policy cross-entropy 1.764 and 1.761. Score against champion-0001: z-only 0.515, q–z 0.535 (95% interval 0.47–0.60). Seed-paired difference +0.020, 95% interval −0.078 to +0.118. | Planned for iteration 3 but never applied: the loop was not restarted, so iterations 3–5 kept z-only targets. Those iterations showed the z-only value head generalizing once the buffer held more games (next row), so the main run stays on outcome-only targets. |
| 2026-11-29 | Does the z-only value head keep overfitting? | Each learner scored on the next iteration's new games, before training on them | Value MSE against always predicting 0: iteration 2, 0.924 vs 0.703; iteration 3, 0.749 vs 0.790; iteration 4, 0.650 vs 0.774; iteration 5, 0.644 vs 0.799 | No. Overfitting was an early, small-buffer effect. |
| 2026-11-29 | Does search help the original network? Is ISMCTS better than determinized MCTS? | Original PPO network, 50 pairs per match, 200-turn cap. MCTS uses 128 simulations in 8 worlds; PIMC splits the same budget over its worlds. | Against the heuristic: no search 0.090, PIMC 0.130, ISMCTS 0.160. Against alpha-beta: 0.020, 0.025 and 0.040. ISMCTS vs PIMC head to head: 29–47–7 (17 capped), 0.610 (95% interval 0.565–0.660), +78 Elo. | ISMCTS clearly beats PIMC at equal budget. Search helps, but the original network stays far below both hand-made baselines. |
| 2026-11-29 | Does modelling the opponent's cards help the search? | Champion-0003 with ISMCTS 128: full belief against `belief=none` and against `belief=hand`, 50 pairs each (exp-v1) | Full vs none: 17–29–33, 21 capped, 0.420 (95% interval 0.355–0.485), −56 Elo. Full vs hand: 22–30–23, 25 capped, 0.495 (0.425–0.570). | Computer mode uses `belief=none`. Run az-v1 keeps `full` so its iterations stay comparable; `none` is a candidate for the next run's self-play. |
| 2026-11-29 | Where should each Computer level sit? | cal-v1: 25 pairs per match, 200-turn cap, no time caps | Alpha-beta 30 nodes vs heuristic 0.550 (0.430–0.660); network ISMCTS (belief none) vs heuristic 0.240 (0.150–0.330); alpha-beta 30 vs network 0.910 (0.840–0.970); alpha-beta 600 vs 30 nodes 0.880 (0.800–0.950) | Easy = network ISMCTS, Medium = alpha-beta 30 nodes, Hard = alpha-beta 600 nodes (default, the previous opponent). Levels removed on 2026-11-30: Computer mode is the 600-node alpha-beta AI only. |
| 2026-11-29 | Does imitating the alpha-beta AI make a better network? | dist-v1: two networks fine-tuned from champion-0003 on 320 alpha-beta games, each searched with ISMCTS 128 (`belief=none`), 50 pairs per match | Tactics 8 of 9 against 6. Against champion-0003: 0.495 and 0.465. Against the heuristic: 0.450 and 0.360, where champion-0003 scores 0.180 on the first's seeds (paired +0.270, 0.175–0.370). | Run az-v2 starts from distilled-ab600 |

## Evaluation

All comparisons use the arena (`npm run ai:arena`), the benchmark pool (`npm run ai:evaluate`) or the experiment plan (`npm run ai:experiments`):

- seeds held out from training, each played twice with colours swapped;
- private observations only, no exploration noise;
- equal search budgets where the engines are comparable;
- W/D/L, turn caps, a bootstrap 95% interval over seed pairs, Elo, latency and search statistics.

The gate is described under [One iteration](#one-iteration) and the ratings under [Metrics and dashboard](#metrics-and-dashboard).

```sh
npm run ai:experiments -- --champion <network.wcnet> --output training-runs/experiments/my-exp          # a plan of controlled matches (default plan: exp-v1)
npm run ai:arena -- --focal mcts:sims=128 --focal-network <network.wcnet> --opponent search --pairs 20   # one paired match
npm run ai:tactics -- --agent search:nodes=600 --agent mcts:sims=128 --network <network.wcnet>         # the tactics suite
node --experimental-strip-types scripts/evaluation/ratings.mjs --experiments training-runs/experiments/exp-v1 --anchor "alpha-beta (600 nodes)"
```

## Performance

### Scaling up

Measured per iteration on the reference laptop:

| Step | Time | Bound by |
| --- | --- | --- |
| Self-play | 34–39 min | CPU: rules engine and ISMCTS in Node |
| Training | about 85 s | CPU: PyTorch; a GPU would help here |
| Gate | 7–45 min | CPU |
| Benchmark on promotion | about 20 min | CPU |

The GPU-acceleratable part is about 2–3% of the time. Search evaluates one position at a time, in process, at 0.1–0.6 ms with the 467,714-parameter network. Engine transitions take about half the search time, so batching inference on a GPU would gain at most about 2×, after a large rewrite. Options, in order of value:

1. **A many-core CPU machine.**
   - Self-play games are independent, and `workers=N` sets the worker count.
   - The reference laptop stops scaling after its 4 performance cores (the table below); a 32–64 vCPU cloud VM should multiply self-play throughput several-fold, by an amount to measure.
   - The Python learner runs on the same machine, or on any machine with a GPU via `device`.
2. **Distributed self-play.** Several machines run `scripts/training/selfplay.mjs` with disjoint `--seed` prefixes. Their shards are copied into one iteration folder, and the loop then trains from the combined folder. Shards are self-contained and named per task, so this needs only a seed scheme and a copy step.
   - Google Colab runtimes can be such workers: install Node, run `selfplay.mjs`, write to Google Drive.
   - A free runtime typically has about 2 vCPUs, so each adds only a fraction of a laptop.
3. **Cheaper iterations.** These are already implemented but off in `az-v1`:
   - resignation (`resign_threshold`, with `resign_check` games played out to measure false resignations);
   - playout cap randomization (`full_search` / `fast_sims`);
   - smaller gates.

### Throughput measurements

Reference laptop: Dell XPS 13 9320, i7-1360P (4 performance and 8 efficiency cores, 16 threads), 32 GB, no CUDA GPU. It throttles, so A/B comparisons are interleaved.

Self-play throughput by worker count (24 games, 128 simulations, PPO network):

| Workers | Games/s | Simulations/s | ms per search |
| ---: | ---: | ---: | ---: |
| 4 | 0.209 | 4,355 | 107 |
| 6 | 0.185 | 3,871 | 178 |
| 8 | 0.242 | 5,054 | 181 |
| 10 | 0.253 | 5,289 | 202 |
| 12 | 0.260 | 5,431 | 217 |

Efficiency cores and hyperthreads add about 25% over the 4 performance cores, with little gain past 8 workers. Training runs about 3,200 samples/s on 4 CPU threads, so 1,000 updates of 256 take about 80 seconds. Self-play dominates the cost of an iteration.

#### Inference

Champion-0003 (`models/az-v1-champion-0003.wcnet`) ran on one CPU thread of the idle laptop, over the first 200 positions of an az-v1 self-play shard (32 proposals per position on average). There were two interleaved rounds, which agreed within 4% (`scripts/benchmarks/inference.mjs`, `python -m alphazero.bench_inference`; reports in `training-runs/bench-inference/`):

| Engine | One position | Per position, batches of 64 |
| --- | ---: | ---: |
| TypeScript, `src/ai/network/inference.ts` (action cache warm, as in search) | 0.07 ms | n/a |
| ONNX Runtime 1.32 | 0.14 ms | 0.13 ms |
| PyTorch 2.15, eager | 0.37 ms | 0.13 ms |

ONNX Runtime matches PyTorch to within 1.1·10⁻⁵. Search evaluates one position at a time, where the TypeScript forward pass is the fastest and needs no inference library. Batching helps only PyTorch, and only on a GPU would it matter. A server round trip per evaluation, more than a hundred per decision, would cost far more than the evaluation itself.

#### Search optimizations

Search-side optimizations, each checked for exact equivalence:

- **Lazy legality.** Search resolves only the actions it selects, instead of a full catalogue per node (about 1.8 ms for a move catalogue, 1 ms for an artifact one).
- **Sparse first layer.** The first layer sums only the non-zero inputs: about 46 of 3,337.
- **Folded action head.** The head is linear after its hidden layer, so one 128-vector is computed per position instead of a 128×128 product per action.
- **Action-activation cache.** Hidden activations are cached by exact input bits. A 98.7% hit rate made searches 1.29× faster in an interleaved A/B, with bit-identical outputs (tested).
- **Transposition caching.** Engine transitions are cached by exact state identity, and network outputs by the actor's own observation.

## History

- Before 2026-11-10 the project had a PyTorch PPO policy and an earlier alpha-beta agent. Their best checkpoints scored 0–20 and 1–19 against the alpha-beta AI described above. Both were removed; the PPO network survives as `training-runs/baselines/ppo-original.wcnet`.
- In 2026-11 the network AI reused the PPO network's architecture, encoding and weights as the starting point for AlphaZero training.
- On 2026-11-29 the network AI became Computer mode's Easy level. On 2026-11-30 Computer mode went back to the single alpha-beta opponent, and the project was reorganized into the folders described here.
