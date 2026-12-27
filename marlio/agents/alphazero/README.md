# AlphaZero: a neural network that guides MCTS

Plain MCTS (`marlio/agents/search/mcts/`) clears 1-1 and 1-3, but it learns
nothing: it judges every new moment by playing random running jumps, and the
next run (or the next level) starts from zero. AlphaZero adds a **neural
network** with two answers:

* **policy**: which of the 6 combos look worth trying here, so the search
  tries those first;
* **value**: how much progress Mario will still make from here, so the
  search can judge a new moment with one quick guess instead of a random
  rollout.

Then the network **learns from the search**: the moves the search chose
become the policy's targets, and the progress that really followed becomes
the value's. A better network makes a better search, which makes better
targets. That loop is AlphaZero.

This folder holds the first two steps of the plan
(`marlio-research/alphazero-network-plan.md` in the project files):

| Step | What | Where |
|---|---|---|
| 1 | What the network sees, and the network itself | `features.py`, `network.py` |
| 2 | MCTS guided by the network (`--net`) | `marlio/agents/search/mcts/planner.py` |
| 3 | Head start: train on plain MCTS's choices | `data.py`, `train.py`, `scripts/collect_mcts_data.py`, `train_net.py`, `eval_net.py` |
| 4 | Self-play: play, learn, repeat | `selfplay.py`, `scripts/train_alphazero.py` |
| 5 | Videos of what the network is thinking | `display.py`, `scripts/render_az_clip.py` |

Steps 1 and 2 give an **untrained** network, which knows nothing, and a
search that can use any network. Step 3 trains it by copying plain MCTS.

## Step 1a: what the network sees (`features.py`)

No pixels. Like MarI/O, everything comes from the game's RAM:

* **The last 4 MarI/O grids** (13x13 blocks around Mario: solid 1, enemy -1,
  empty 0), one per move, oldest first. One grid is a photo; four are a short
  clip, so the network can tell which way a Goomba walks, or whether Mario
  is rising or falling. 4 x 169 = 676 numbers.
* **12 numbers the grid can't show**: Mario's speed (left/right and up/down),
  on the ground or not, A held (he only jumps on a *new* press), B held,
  small/big/fire, where he is *inside* his 16-px block (the grid is coarse,
  but whether a jump clears a pipe is a matter of pixels), how far across the
  screen he is, and which way he faces.

That is 688 numbers. Every node of the search tree keeps its own last-4
grids, so a future the search imagines gets the clip of the moves that led
to it, not the real game's.

The grid built from the search emulator's RAM (stable-retro) is the same as
the one NEAT sees through nes-py: in `tests/test_alphazero.py`, all 130
moments where Mario stood at the same spot in both emulators gave identical
grids.

## Step 1b: the network (`network.py`)

    688 inputs -> 256 -> 128 -> policy: 6 probabilities, one per combo
                             \-> value: progress to come, in pixels

A small multi-layer perceptron with ReLU, **210,000 weights**. The value means
*the pixels Mario will still gain over the next ~100 moves (~7 s), minus 400 if
he dies, plus the flag bonus, each move's pixels counting 0.99 as much as the
move before*. It is progress *still to come*, not "Mario's x", because the
grid doesn't show where in the level Mario is. And because later pixels count
less, reaching the flag sooner is worth more, which is what plain MCTS needed
an "earlier flag" bonus for.

A new network's two heads start at **zero**: the policy is 1/6 for every
combo and the value is 0 everywhere. So an untrained network knows nothing,
but it doesn't mislead the search with random guesses either.

It runs in plain numpy (training, in step 3, will use PyTorch and save into
the same file format). Saved as JSON, like the NEAT genomes: shape and
settings readable, weights as base64.

    uv run python -m marlio.agents.alphazero.network nets/untrained.json

## Step 2: MCTS guided by the network

`MCTSPlanner(..., net=network)` (`--net` in `scripts/play_mcts.py`) changes
two of MCTS's four steps. Without a network nothing changes: plain MCTS plays
exactly the same moves as before (checked against `trained/mcts-1-1.json`).

**Select: PUCT instead of UCB1.**

    PUCT = Q + c_puct * P * sqrt(N_parent) / (1 + N_child)

`P` is the policy's probability for that combo. A combo the network likes
gets explored more. Combos not tried yet compete with the tried ones (their
`Q` is the parent's, a little lowered), so the search no longer has to try
all 6 combos at a node before going deeper: with a trained policy, it goes
deep along the likely moves.

**Roll out: replaced by the value.** A new node is scored as its x (minus the
death and damage penalties, plus the flag bonus, as before) **plus the
network's value**. One guess instead of up to 80 frames of random play.
`--rollout-mix 0.5` scores half by a random rollout and half by the value, as
AlphaGo did while its value network was still weak; it is how the next steps
can start without being blind.

**Backup** stays as it is (`--backup max` by default: the game is
deterministic, so the best future found under a move is a real one).

**The network alone**: `--net x.json --simulations 0` plays the policy's
favourite combo at every move, with no search at all. That is the test that
the network has *learned* (plain MCTS can't play without searching).

```bash
uv sync --extra sound
uv run python scripts/play_mcts.py --net untrained --no-render                     # value only
uv run python scripts/play_mcts.py --net untrained --rollout-mix 0.5 --no-render   # half rollouts
uv run python scripts/play_mcts.py --net untrained --simulations 0 --no-render     # network alone
```

### What an untrained network does on 1-1 (50 simulations per move)

| Setting | Result | Simulations | Wall time (cloud sandbox, 1 core) |
|---|---|---|---|
| Plain MCTS (no network) | cleared, 17.8 s of game | 13,350 | ~5-7 min |
| Untrained network, value only | stuck at the tall pipe (x 724) until the clock ran out | 100,000 | 6 min |
| Untrained network + half rollouts | **cleared, 18.2 s of game** | 13,700 | 7 min |
| Untrained network alone | runs right into the first Goomba (x 315) | 0 | 0.5 s |

This is what we expect before training: a value of 0 everywhere means the
search only sees the next ~1 s of progress, and the tall pipe needs a jump
whose payoff comes later. With half rollouts it plays like plain MCTS. Steps
3 and 4 are what teach the value to see past the pipe.

**Speed.** One simulation with the network (value only) takes ~3.5 ms on this
sandbox, against ~33 ms for plain MCTS on the same machine (its rollouts play
up to 80 frames): about **10x faster**. Of the 3.5 ms, the emulator (load a
savestate, play 4 frames, read Mario's info after each) is ~2.5 ms, the grid
~0.2 ms and the network ~0.1 ms. The plan's cost estimate assumed ~1.5 ms; on
this sandbox it is about twice that, so the training estimates in the plan may
be ~2x low (still under an hour or two on the Mac for 1-1, a few dollars at
most on Modal).

## Step 3: a head start, by copying plain MCTS

Self-play (step 4) starts the loop "search -> learn -> search better". With
an untrained network the first searches are blind (value 0 everywhere:
stuck at the tall pipe), so first the network **copies plain MCTS**, which
already clears 1-1 and 1-3. This is *imitation*: no new search method yet,
just learning from a good teacher.

**1. Collect** (`scripts/collect_mcts_data.py`, `data.py`). Plain MCTS plays
many **stretches** of a level, 50 simulations per move. Each starts at a
random point along MCTS's own winning run (20% at the level start), and
Mario first stands still for a random 0-30 frames, so every stretch is a
little different (the game is deterministic: the same moment gives the same
game). At every move we save one **sample**:

* what the network would see then (688 numbers),
* how the 50 simulations split over the 6 combos (the **policy target**),
* afterwards, the **value target**: the progress that really followed,
  `r_t + 0.99 r_{t+1} + 0.99^2 r_{t+2} + ...` over at most 100 moves, where
  `r` is the pixels gained in a move, -400 for dying, -200 for getting hurt,
  +2,000 for the flag. The game is deterministic, so this is exact, not a guess.

A sample whose 100 moves of future were cut off (the stretch ran out of
moves) would get too low a value, so it is left out.

**2. Train** (`scripts/train_net.py`, `train.py`). The network sees each
sample and is nudged to make (a) its policy agree with the search's split
(cross-entropy loss) and (b) its value match the real progress (Huber loss:
squared for small misses, in proportion for big ones, so the few samples
just before the flag don't drown the others). Batches of 256, the Adam
optimiser, 40 epochs. Whole stretches (15%) are held out: the network never
trains on them, and their loss tells whether it learned something general
or only memorised. The weights from the best held-out epoch are kept.
Plain numpy, so there is nothing to install; the maths is ~100 lines and is
checked against finite differences in the tests.

**3. Test** (`scripts/eval_net.py`). Whole levels from 10 random start
delays, three ways: the **network alone** (no search), and the network
guiding MCTS with **10** and **50** simulations (value only, no rollouts).
Two networks: one trained on 1-1 and 1-3, and one on 1-1 only, to see
whether anything carries over to a level it never saw (1-3).

```bash
uv sync --extra sound
uv run python scripts/collect_mcts_data.py --level 1-1 --stretches 40 --out runs/az-data
uv run python scripts/collect_mcts_data.py --level 1-3 --stretches 40 --out runs/az-data
uv run python scripts/train_net.py runs/az-data/1-1 runs/az-data/1-3 --out trained/az-head-start.json
uv run python scripts/train_net.py runs/az-data/1-1 --out trained/az-head-start-1-1-only.json
uv run python scripts/eval_net.py trained/az-head-start.json --out runs/az-eval/both
uv run python scripts/play_mcts.py --plan runs/az-eval/both/1-1-sims0-run0.json   # watch a run
```

### Results (Alan's Mac mini, 10 cores, 2026-12-27)

Data: 10,527 samples (6,588 from 1-1, 3,939 from 1-3), from 80 stretches,
collected in 16 min. Training takes seconds.

**First try: copy the visit split. It didn't learn the policy.** Plain
MCTS spreads its 50 simulations almost evenly over the combos. On 1-1 its
top combo gets ~32% of them on average, because mid-jump most combos are
about as good. The policy loss went from 1.79 (= ln 6, a uniform guess) to
1.78: there was almost nothing to copy. No network cleared a level, and none
beat the untrained one. So `train_net.py` now copies **the move played** by
default (`--policy-target played`; `visits` is the old target).

**Second try: copy the move played** (3 runs per setting, x = furthest x reached):

| Network | Search | 1-1 | 1-3 |
|---|---|---|---|
| untrained | alone (no search) | dies, x 315 | dies, x 291 |
| head start (both levels) | alone (no search) | x 722 | x 750 |
| untrained | 50 sims, value only | stuck, x 723 | x 291 |
| head start (both levels) | 50 sims, value only | x 1,412 | x 385 |
| head start (both levels) | 10 / 50 sims, half rollouts | cleared 0/3, 1/3 | 0/3 (x 888-933) |
| **untrained** | **10 / 50 sims, half rollouts** | **cleared 3/3, 3/3** | **cleared 3/3, 3/3** |

What this shows:

* The head start **did teach something**: the network alone goes 2.3x
  (1-1) and 2.6x (1-3) further than an untrained one, and its value lets a
  value-only search pass the tall pipe on 1-1 (x 1,412 against 723).
* It is **not enough to clear a level**, and with half rollouts its guidance
  **hurts**: the untrained network clears every run, the trained one 1 of 12.
* Why, most likely: (1) it **overfits**. The held-out policy loss is lowest
  around epochs 27-37 (1.62), then rises while the training loss keeps falling,
  and the top move agrees with MCTS only ~45% of the time. ~10k samples from 80
  near-identical stretches is little data. (2) **It only saw MCTS's winning path.**
  When the search tries a move MCTS never made (standing at a pipe, a bad jump),
  the network is guessing about a moment it has never seen. A confident wrong
  prior then pulls the search away from what the rollouts would find.

That second problem is the reason AlphaZero trains on its **own** games
(self-play, step 4): the moments where it goes wrong become its training data.

## Step 4: self-play (play, learn, repeat)

```bash
uv run python scripts/train_alphazero.py --out runs/az-selfplay      # 12 rounds on 1-1 and 1-3
uv run python scripts/play_mcts.py --plan runs/az-selfplay/tests/round_12_1-1_sims0_delay0.json
```

Every **round** has three parts (`scripts/train_alphazero.py`, `selfplay.py`):

1. **Play.** 20 games per level, in parallel, with MCTS guided by the
   current network (32 simulations a move). Each game starts at the level
   start (30%) or somewhere along a known winning run, after standing still
   0-30 frames. It ends when Mario dies, reaches the flag, or makes no new
   progress for 60 moves (4 s): being **stuck** is a real outcome, and its
   moments (progress to come: about 0) are exactly what the head start never
   saw. Every move is a sample, as in step 3.
2. **Learn.** 6 passes over the games of the last 4 rounds (older games came
   from a weaker network). The network keeps learning from where it was:
   one network, getting better round after round.
3. **Test.** Each level from the start (standing still 0, 12 and 24 frames),
   with no randomness: the **network alone**, and **network + 32 simulations**.
   One row per round goes to `log.csv`, one per test game to `tests.csv`, and
   every test game's buttons to `tests/`, ready for a video.

**Exploration**, because the game is deterministic and a network that always
picks the same move plays the same game forever: random start points and
delays; **root noise** (25% of the root's policy is replaced by random
Dirichlet noise, so the search sometimes looks hard at a move the network
dislikes); and the first 15 moves of a game are drawn at random in
proportion to the search's visits. Tests use none of this.

**Rollouts are phased out.** An untrained network with half rollouts
already clears both levels (step 3's table), so round 1 starts there:
`rollout_mix` 0.5, then lower every round, reaching 0 (network value
only) at round 9. If the network learns, the search keeps clearing the
levels as the rollouts go; if it doesn't, the tests show where it fails.

**Policy target:** the move played (as in step 3, where the search's visit
split was too flat to learn from); `--policy-target visits` is textbook
AlphaZero.

The run can be stopped and started again: it carries on after the last
finished round (`net_latest.json`).

### Results (Alan's Mac mini, 10 cores, 12 rounds in 57.5 min, 2026-12-27)

`trained/az-selfplay.json` is the network after round 12; `trained/az-selfplay-log.csv`
has one row per round, `az-selfplay-tests.csv` every test game, and
`az-selfplay-tests/` the buttons of the last round's tests plus the fastest clears.

| Round | Rollout mix | Self-play games cleared (of 40) | 1-1, net + 32 sims | 1-3, net + 32 sims | 1-1 alone, best x | 1-3 alone, best x |
|---|---|---|---|---|---|---|
| 1 | 0.50 | 4 | 2/3 | 2/3 | 315 | 291 |
| 3 | 0.38 | 19 | 0/3 | 0/3 (x 905) | 434 | 291 |
| 5 | 0.25 | 12 | 3/3 | 0/3 (x 1,464) | 595 | 291 |
| 6 | 0.19 | 22 | 3/3 | 3/3 | 675 | 291 |
| 9 | **0** | 31 | **3/3** | **3/3** | 673 | 381 |
| 12 | **0** | 28 | **3/3** | **3/3** | 595 | 379 |

What this shows:

* **The value network learned to replace the rollouts.** With no rollouts,
  an *untrained* network's search got stuck at the tall pipe of 1-1 (x 723)
  and at the start of 1-3 (x 291). After self-play the same search, now
  guided by the trained network, clears both levels every time (1-1 in 298
  moves, 1-3 in 209). Self-play went from clearing 4 of its 40 games to ~30.
* **It is cheap.** A test game now takes seconds: 32 simulations a move, no
  rollouts, ~3.5 ms a simulation. Plain MCTS needed 50 simulations a move
  with rollouts, ~10x the compute, about 5-7 min a level on one core.
* **The network alone doesn't clear a level yet** (best x 595-1,123 on 1-1,
  ~380 on 1-3). The policy agrees with the search 98% of the time on
  held-out moments, but small mistakes add up without a search to catch them.
* **Caveat: this may be memorising, not general play.** The tests start at
  the level start, and the three start delays (0, 12, 24 frames) give
  *identical* games: in Super Mario Bros enemies appear when the screen
  scrolls to them, not on a clock, so standing still at the very start
  changes nothing. Each test row is really one game per level, and the
  held-out samples come from the same two levels. The real check is a
  level the network never trained on.

### On levels it never trained on (1-2, 1-4, 2-1)

One run per setting (the start delay doesn't change the game), furthest x reached:

| Level | Self-play net alone | Self-play net + 32 sims | Self-play net + 100 sims | Untrained, value only, 100 sims | Untrained + half rollouts, 32 sims |
|---|---|---|---|---|---|
| 1-2 | 292 | 290 | 1,730 | 2,675 | **cleared** |
| 1-4 | 38 | 38 | **cleared** | 451 | **cleared** |
| 2-1 | 323 | 1,635 | 3,026 | 473 | **cleared** |

So the network **learned some of it in general and memorised the rest**. On 2-1 and 1-4
its value guides a no-rollout search much further than an untrained one
(and clears 1-4). But with only 32 simulations it stalls early on all three (on 1-4 it
never leaves the start), and random rollouts are still the safer judge on a new level.
Training on two levels is not enough to play Mario in general: the next step is
self-play on more levels at once.

## Step 5: clips of what the network thinks

```bash
uv run python scripts/render_az_clip.py trained/az-selfplay-tests/rounds/round_06_1-1_sims32_delay0.json \
    --net trained/az-selfplay-rounds/net_round_06.json --title "Self-play round 6 of 12" \
    --subtitle "network + 32 simulations, 19% rollouts" --record clips/r06-1-1.mp4
```

The renderer replays a saved test game, which is the same game because the emulator is deterministic. At every move it
shows the network the input it had then. The panel (`display.py`) shows:

- its 13x13 view, plus the 3 moves before;
- its policy bars, with the move actually played in yellow (with search on, the search can overrule the policy);
- its value, the progress it expects in the next ~7 s.

`--clean` records the game only. The round networks are in `trained/az-selfplay-rounds/`, and every round's test
games are in `trained/az-selfplay-tests/rounds/`.
