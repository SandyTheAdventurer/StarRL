# StarRL

Hannibal is a StarCraft II Zerg bot that learns to play from scratch with reinforcement
learning, without human replays or imitation pretraining. It trains with PPO through a
curriculum that starts against an opponent that never fights back and ends in a league
of the hardest built-in AI, scripted bots and its own past snapshots. It is built on
[python-sc2](https://github.com/BurnySc2/python-sc2) and PyTorch.

## How it works

**What it sees.** Each step, Hannibal gets an 8-channel 64×64 map image, 16 resource and
supply features, and up to 144 entity tokens: its own units and structures, and the
enemy's that it can see.

**The network.** A CNN encodes the map, a transformer the entities and an MLP the
resources, and an LSTM carries memory from step to step. The policy picks one of 47
actions in two stages, first a type (macro, production, combat, tech) and then the
action. It also points at a target entity for attacks and retreats, and sets two
continuous parameters: how many units to commit, and how aggressively. A mask rules out
actions that can't be taken. Scaffold (`hannibal/scaffold.py`) turns each choice into
game commands, and casts the spells of ravagers, infestors, swarm hosts and vipers
itself.

**Training.** One round is one game. `train.py` asks the curriculum for an opponent and
plays the game, updating the network with PPO every 2048 steps and when the game ends.
Several games run at a time (three by default), each with its own rollout buffer, all
training the same network.
The reward is the game's result plus shaping, scaled down stage by stage so that winning
becomes the goal. Potential-based shaping credits economy, army, tech and base safety as
they grow, and each game pays it back at the end, so it speeds up learning without
changing what is worth doing. A trade term credits the resources destroyed minus the
resources lost, and that credit stays. A stage is passed by winning enough of its
recent games:

| Stage | Opponents | To pass |
|---|---|---|
| first_blood | an idle bot that never builds or fights | 80% of 20 games |
| very_easy | the built-in AI on VeryEasy | 80% of 20 |
| easy | Easy, with Lair tech unlocked | 75% of 20 |
| medium | Medium and MediumHard, everything unlocked, all ladder maps | 70% of 30 |
| hard | Hard, scripted rushes and cheese, the first self-play | 60% of 40 |
| league | self-play, Harder and VeryHard, scripted bots | last stage |

Self-play opponents are saved snapshots of Hannibal, called Scipio. Prioritized
fictitious self-play favours the snapshots Hannibal still loses to.

## Layout

```
train.py, train.toml    training, with the curriculum and its settings
play.py, play.toml      play a checkpoint against an opponent
hannibal/               the bot
  agent.py              StarAgent: the network and its PPO training
  scaffold.py           the game interface: observations, actions, rewards, metrics
  networks.py           the encoders and policy heads
  rollout.py            the rollout buffer and return normalization
  curriculum.py         stages, opponent sampling and self-play
  evaluation.py         performance scores, radar charts and Elo
opponents/              scripted opponents (python-sc2's example bots)
aiarena/                the AI Arena ladder bot, and build.py to package it
tools/reward_probe.py   prints the shaped reward of every step of a game
tests/                  pytest tests
```

The scripts read their settings from TOML files (`train.toml`, `play.toml`,
`tools/reward_probe.toml`) and take no command-line options.

## Setup

1. Install StarCraft II: the [Linux package](https://github.com/Blizzard/s2client-proto#downloads)
   (4.10), with the ladder and melee map packs in `StarCraftII/maps`.
2. Set `SC2PATH` to the StarCraft II folder, for example
   `export SC2PATH="$PWD/StarCraftII"`.
3. Install the Python packages (Python 3.11 or newer): `pip install -r requirements.txt`.
   To train on an NVIDIA GPU, install the CUDA build of torch.

Run everything from the repo root.

## Train

```
python train.py
```

`train.toml` sets the number of games, how many run at a time, the curriculum stages
and logging. Each game takes about 1 GB of RAM per SC2 process (two against a bot, one
against the built-in AI), on top of about 3 GB for `train.py`. Press Ctrl+C to stop: the
games in progress finish, then a checkpoint and the training state are saved, and the
next run resumes from them. A second Ctrl+C ends the games at once. Output for model architecture 3:

- `checkpoints/arch3/hannibal_v<N>.pt`: snapshots, which are also the self-play pool
- `training_state_arch3.json`: the round, curriculum progress, recent results and the
  alag run, which the next run resumes from
- `elo_ratings_arch3.json`: Elo ratings of Hannibal and its opponents
- `logs/`: [alag](https://pypi.org/project/alag/) runs with each round's metrics and
  radar chart, promotions, and the snapshots saved. Run `alag` to open the viewer on
  port 6100.

## Play

Set the checkpoint and the opponent in `play.toml`, then run:

```
python play.py
```

## Tests

```
python3 -m pytest -n 6 --dist loadfile               # CPU tests, in parallel
python3 -m pytest tests/test_model_gpu.py -m gpu -s  # GPU speed and memory, alone
python3 -m pytest tests/test_scaffold.py -m game -s  # every action on a live game
```

The GPU and game tests only run when asked for with `-m gpu` or `-m game`.

## Reward probe

`tools/reward_probe.py` plays short games and prints the shaped reward of each step, to
check its scale and sign. Its settings are in `tools/reward_probe.toml`.

```
python -m tools.reward_probe
```

## AI Arena

To enter Hannibal on the [AI Arena](https://aiarena.net) ladder, set `checkpoint` in
`play.toml`, then run:

```
python -m aiarena.build
```

This writes `hannibal.zip`, holding the bot, the part of the `hannibal` package it
imports, and the checkpoint without its optimizer state. AI Arena's bot image provides
python-sc2 and torch. To try the zip first, extract it to an empty folder and run
`python run.py` there: it plays one game against the built-in AI.
