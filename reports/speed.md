# Faster training and evaluation, 22 December 2026

On the laptop (Ryzen 7 4800H without turbo, RTX 3050 with 4 GB, 15 GB of RAM):

| | Before | After |
|---|---:|---:|
| The whole training loop, steps a second | 70 (3 games) | 175 (6 games) |
| Memory of a game's Python process | 1.4 to 1.8 GB | 0.07 GB |
| PPO update, one pass over 1,024 steps | 2.49 s | 1.02 s |
| Network, a round for six games | 19 ms | 5.4 ms |
| Building a step's observation, early / later in a game | 4.8 / 8.6 ms | 2.7 / 4.9 ms |
| Recorded play in memory | 55 KB a step | 2.1 KB |

"Before" is speedling3 at noon, after turbo was turned off (21 batches). "After" is batches 2
to 7 of a trial in a throwaway copy. The other rows were measured side by side.

## What limited it

A game used one CPU thread of 16 but 2.5 to 2.9 GB of RAM. Scripted teachers, without a network,
played 171 steps a second in three games and 301 in six. So memory was the limit. Only 20 MB
of a game's Python process was the network. PyTorch took 290 MB and its GPU code over 600 MB.

## What changed

- **One process runs the network for all games** (`hannibal/network_process.py`). A game's
  process (`hannibal/game_process.py`) has the bots and no torch. `hannibal/playing.py` holds
  the playing logic both ways of running share.
- **The network's work is recorded** (`hannibal/deciding.py`). A round was 260 small jobs: 3 ms of
  computing for the GPU, and 10 ms for the CPU to start them. CUDA graphs start them at once.
- **Empty unit slots are left out.** 70% of the 376 slots are empty on average.
- **Map details only where an order has a target**, about one step in ten.
- **The observation** is built while the game works out what each unit can do.
- **Recorded play is compressed** in blocks of 32 steps.
- **Unused memory is compressed when memory is short** (`hannibal/memory.py`). SC2 touches about
  240 MB of its 1.05 GB while it plays, and 46% of it is zeros. It needs a systemd service.
- **Processes end with the trainer**, however it ends. A killed trainer used to leave its games
  running.

## Nothing else should change

- Loss, KL and gradients match the old code in full precision (relative differences below 1e-4).
- Observations matched on all 2,168 steps of a game with up to 311 units.
- The recorded network chose the same orders in 360 of 360 recorded steps. Its values differ by up
  to 0.014 because the GPU's default convolutions are low-precision and depend on the batch
  size. With exact ones they differ by 4e-6.
- The round 1 late-game model won 19 of [the 40 matchups](new_processes_matched.jsonl) it had won 15
  of with the old code (10 matchups to 6, p = 0.45). Median supply at 10 minutes was 71, against 78.
  The 40 games took 17 minutes. With four processes and the old code, 80 took an hour.

## Limits now

Eight games reached 200 steps a second, but then the update keeps the GPU busy all the time and
falls behind, and both chips run hotter (84 and 86 C). With six it is busy three quarters of
the time.

Tried and left out: torch.compile (1 ms a step for a minute of preparation), sharing identical
memory between games (6% is identical), and doing without huge pages (3%). SC2's quick save
could play an opening once and go on from it several times: it loads in 0.6 s, but afterwards
some units ignored orders, and the game's clock starts from zero.
