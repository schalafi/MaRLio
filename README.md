# MaRLio

![MaRLio](docs/images/marlio-logo.png)

Super Mario Bros. solved by learning algorithms, shown interactively.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/schalafi/MaRLio)

The first milestone is a Python version of SethBling's
[MarI/O](https://gist.github.com/SethBling/598639f8d5e8afb5453a0b9519be51ff),
which uses NEAT ([Stanley & Miikkulainen, 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf))
to evolve a neural network that beats World 1-1. The repo is laid out so
other algorithms (PPO, DQN, ...) can be added and compared on the same game.

## Run it in GitHub Codespaces

1. On GitHub, click **Code → Codespaces → Create codespace**. Setup uses
   [uv](https://docs.astral.sh/uv/) to create `.venv` with everything
   installed (takes a few minutes the first time). The terminal's `python`
   is that environment.
2. Open the **Ports** tab, find **Desktop (game window)** (port 6080) and
   click the globe icon to open it in a browser tab. Click **Connect**; the
   password is `vscode`.
3. In the Codespace terminal, run:

   ```bash
   python scripts/random_agent.py
   ```

   The game window appears in the desktop tab.

## Run it locally

Needs Python 3.13+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync                                  # creates .venv from uv.lock
uv run python scripts/random_agent.py
```

On Linux you may also need `sudo apt-get install libgl1 libglu1-mesa`.

## What's here

```
marlio/
  env.py          make_env() for pixel-based RL, make_marios_env() for MarI/O
  inputs.py       MarI/O's 13x13 input grid, read from the game's memory
  fitness.py      how good a run was, on any level (coins, kills, power-ups, ...)
  controller.py   MarI/O's 6-button controller
  agents/         one module per algorithm, all sharing the Agent interface
    base.py
    random_agent.py
    neat/           MarI/O's NEAT: genomes, species, network, overlay
                    (inside-the-network.md explains the trained network)
    search/         search algorithms on emulator savestates (README.md: plan + diagram)
      game.py         stable-retro game with save()/load() at any moment
      display.py      draws a search tree over the game
      astar/          A* that re-plans every 4 frames (clears 1-1, 1-4, 2-1)
      mcts/           Monte Carlo Tree Search (clears 1-1, 1-3)
      goexplore/      Go-Explore phase 1 (archive of cells; clears 1-1, 1-3)
  video.py        live window at game speed, and .mp4 recording
  sound.py        the game's sound for recordings (stable-retro in lockstep with nes-py)
scripts/
  random_agent.py       watch random play
  show_inputs.py        watch the game and the grid the network sees
  make_input_figure.py  regenerate the figure in docs/
  train_neat.py         evolve networks until one clears World 1-1
  train_until_solved.py train a level, starting over from another population when it gets stuck
  play_neat.py          watch a trained network play, with its network drawn on top; --record saves an .mp4, --sound adds the game's sound
  plot_neat_progress.py chart a training run's progress
  record_generations.py one clip per generation of a training run, plus a progress montage
  animate_network.py    animations of the network on its own: its parts, and how it evolves
  play_astar.py         watch A* search and play a level, its search tree beside the game; --record (with sound)
  compare_search.py     breadth-first, Dijkstra, greedy, A* and weighted A* from the same moment, side by side
trained/
  neat-1-1.json         a network that clears World 1-1
  neat-1-1-generations/ the best network of every generation, two seeds (see its README)
  astar-1-1.json, ...   the buttons A* played to clear 1-1, 1-4 and 2-1 (replay with play_astar.py --plan)
docs/
  01-environment-and-inputs.md   step 1 explained
  02-neat.md                     step 2 explained
  03-overlay-and-recording.md    step 3 explained
tests/
```

To add an algorithm, put it in `marlio/agents/` as a subclass of `Agent`
(one method: `act(observation) -> action`), and pick the environment that
matches what it needs to see.

## Docs

1. [The environment and what the agent sees](docs/01-environment-and-inputs.md)
2. [Evolving a network with NEAT](docs/02-neat.md)
3. [Watching the network think, and recording it](docs/03-overlay-and-recording.md)
4. [Inside the network that clears World 1-1](marlio/agents/neat/inside-the-network.md)
5. [Search algorithms: A\*, MCTS, Go-Explore](marlio/agents/search/README.md) (plan, architecture diagram, design decisions)
6. [A\* on the emulator](marlio/agents/search/astar/README.md)
7. [A\* explained: Mario as a search problem, and A\* vs uninformed search](marlio/agents/search/astar/concepts.md)

## Train MarI/O

All options are in [marlio/agents/neat/README.md](marlio/agents/neat/README.md).

```bash
python scripts/train_neat.py --watch              # watch each generation's best in the desktop tab
python scripts/play_neat.py runs/neat/best.json   # replay the best network
```

A network that already clears World 1-1 (evolved in 67 generations) is in
`trained/`:

```bash
python scripts/play_neat.py trained/neat-1-1.json                               # live, with the network on top
python scripts/play_neat.py trained/neat-1-1.json --record videos/neat-1-1.mp4  # also save an .mp4
python scripts/play_neat.py trained/neat-1-1.json --record videos/neat-1-1.mp4 --sound  # ... with the game's sound
python scripts/record_generations.py trained/neat-1-1-generations/seed0/genomes videos/seed0  # a clip per generation
```

![The trained network playing, with its network drawn on top](docs/images/network-overlay.png)

## Watch A\* search

Needs stable-retro (`uv sync --extra sound`). See
[marlio/agents/search/astar/README.md](marlio/agents/search/astar/README.md).

```bash
python scripts/play_astar.py                                   # World 1-1, live
python scripts/play_astar.py --fresh --explain 500             # pause and show big searches growing
python scripts/play_astar.py --level 2-1 --record videos/astar-2-1.mp4 --no-render   # .mp4 with sound
python scripts/play_astar.py --plan trained/astar-1-1.json     # replay a saved run, no search
```

![A* searching over World 1-1](docs/images/astar-1-1.png)

## Tests

```bash
uv run pytest
```
