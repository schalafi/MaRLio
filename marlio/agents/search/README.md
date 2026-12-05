# Search algorithms: A\*, MCTS, Go-Explore

NEAT *learns* a network that plays Mario. The algorithms in this folder
don't learn anything. They **look ahead**: before every move they try many
possible futures on the emulator, see what happens, and pick the best one.
That only works because the NES is a perfect, deterministic simulator of
itself: save the console's state, try some buttons, load the state again,
try other buttons.

These are the baselines from [NEXT_FRONTIER.md](../../../NEXT_FRONTIER.md)
(section 3). They answer "is this level solvable with this button menu, and
how?", cheaply, and they are the building blocks of AlphaZero (MCTS + a
network) and Go-Explore phase 2 (search + learning).

| Algorithm | Status | Idea in one line | Docs |
|---|---|---|---|
| **A\*** | working, clears 1-1, 1-4, 2-1 ([concepts and comparison with uninformed search](astar/concepts.md)) | grow the cheapest-looking future first, aiming at the right edge of the screen | [astar/README.md](astar/README.md) |
| **MCTS** | planned | try each move many times with random play after it, keep the move that worked best on average | [mcts/README.md](mcts/README.md) |
| **Go-Explore** | planned | remember every new place reached, go back to promising ones and explore from there | [goexplore/README.md](goexplore/README.md) |

## How it fits together

```mermaid
flowchart TB
    subgraph deps["Python packages (uv)"]
        gsmb["gym-super-mario-bros<br/>(ships the SMB ROM)"]
        retro["stable-retro<br/>(FCEUmm NES emulator,<br/>extra: sound)"]
        nespy["nes-py<br/>(NES emulator used by<br/>gym-super-mario-bros)"]
        ffmpeg["imageio-ffmpeg<br/>(bundled ffmpeg)"]
        pil["Pillow"]
    end

    subgraph search["marlio/agents/search/ (this folder)"]
        game["game.py: Game<br/>boots the ROM at a chosen level,<br/>save() / load() savestates,<br/>reads Mario's x, y, death, flag from RAM"]
        actions["actions.py<br/>6 button combos, held 4 frames"]
        display["display.py: SearchDisplay, LevelMap<br/>game + search tree + difficulty strip;<br/>end-of-level map"]
        subgraph astar["astar/"]
            planner["planner.py: AStarPlanner<br/>one search from one moment"]
            agent["agent.py: play_level / replay<br/>search, play 1 move, repeat"]
        end
        mcts["mcts/ (planned)"]
        goex["goexplore/ (planned)"]
    end

    subgraph shared["marlio/ (shared with NEAT)"]
        video["video.py<br/>LiveViewer (window), VideoRecorder (.mp4 + sound)"]
        controller["controller.py<br/>button bits"]
        neat["agents/neat/<br/>(uses nes-py, not stable-retro)"]
    end

    script["scripts/play_astar.py<br/>window, --record, --explain,<br/>--plan replay, 10 s outro"]
    out[("runs/astar-W-S.json (buttons played)<br/>videos/*.mp4")]

    gsmb -- "smb1_rom_path()" --> game
    retro -- "RetroEmulator: step, get_state,<br/>set_state, get_screen, get_audio" --> game
    gsmb --> nespy --> neat
    controller --> actions
    game --> planner
    actions --> planner
    planner --> agent
    game --> mcts
    game --> goex
    agent --> script
    display --> script
    pil --> display
    video --> script
    ffmpeg --> video
    script --> out
```

One emulator per process: stable-retro refuses to create a second one, so
`Game` keeps the real game *and* every future of the search in the same
emulator, switching between them with savestates.

## Design decisions

**stable-retro, not nes-py, for search.** nes-py (the emulator under
gym-super-mario-bros and NEAT) keeps a single savestate slot; a search tree
needs thousands. stable-retro's NES core keeps any number (each 13 KB),
runs about 4,700 frames per second here including the loads (nes-py: about
1,000), and has a sound chip. We only borrow the ROM file from
gym-super-mario-bros, and read Mario's position, death and flag from the
same RAM addresses it uses, so x means the same as in the NEAT runs.

**The whole run lives in one emulator, so sound is free.** The moves A\*
picks are played on the same emulator that searched them, and its audio is
what goes in the video. NEAT needs `marlio/sound.py` to run stable-retro in
lockstep with nes-py; search doesn't. `stable-retro` is still the optional
`sound` extra (`uv sync --extra sound`), so search needs it installed.

**Open-loop plans, saved as button lists.** The emulator is deterministic,
so a run is just the list of controller bytes A\* played. `--plan` replays
it instantly, frame-exact, without searching.

**Re-plan after every move (receding horizon).** A plan is computed to the
right edge of the screen, but only its first move is played. New enemies
appear at the edge all the time; re-planning sees them. The rest of the
plan is kept and tried first next time, which makes most searches a few
dozen nodes instead of thousands. `--fresh` turns that off to show the full
search every time.

**Six actions, 4 frames each.** Every extra combo multiplies the tree's
width. Walking right was dropped (running is just as precise at this step
size). 4 frames = 1/15 s: fine enough for pixel-exact jumps, coarse enough
to see a whole screen ahead.

**Pits count as death as soon as Mario is in one.** The game only notices
a pit death once Mario has fallen off the screen, 10-15 frames later; until
then such a future looks great to the search (it moved right!). `Game`
marks Mario dead once his sprite is below ground level.

**Show the tree, not the path.** The first version drew each future's
trajectory over the game; it looked like a tangle and didn't show how hard
a move was. A search explores a tree of futures, and in Mario many of them
share a spot on screen (same place, different speed or timing), so the
picture is now the tree itself beside the game, a bar per move for how many
futures it needed, and a level map at the end. Nodes only need `parent`,
`depth`, `status` and `info`, so `display.py` will draw MCTS and
Go-Explore too.

**Recording like NEAT.** Same `VideoRecorder` and `LiveViewer`
(`marlio/video.py`): 60 fps at real game speed, AAC sound, and 10 s of play
after the flag (`--outro`).

## Adding the next search algorithm

1. Make a subfolder (`mcts/`, `goexplore/`) with its own README explaining
   the idea, like `astar/README.md`.
2. Use `Game` for the emulator and `ACTIONS` for the menu.
3. Give tree nodes `parent`, `depth`, `status` and `info` so `SearchDisplay` can
   draw them, and a `scripts/play_<name>.py` that copies the recording and
   outro parts of `play_astar.py`.
