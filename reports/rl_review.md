# RL code review, 21 Dec 2026

Checked before the first overnight arch5 run: the reward, the orders the student may give,
and the PPO update. Every claim below was measured in a game or on recorded student games.

## Bugs fixed

1. **Own losses were not counted** (`hannibal/scaffold.py`, `_lost_value`). SC2 splits losses
   over two score counters, and the reward read only "lost". Everything our own side destroys
   is in "friendly fire", exploding banelings included. A cancelled building lowers "lost".

   | In a game | Trade reward before | After |
   |---|---:|---:|
   | Hatchery started and cancelled | +0.138 | -0.038 |
   | Extractor started and cancelled | +0.035 | -0.003 |
   | Evolution chamber started and cancelled | +0.054 | -0.009 |
   | Spine crawler started and cancelled | +0.063 | -0.013 |
   | Own evolution chamber killed | 0 | -0.063 |
   | 4 banelings exploded on nothing | 0 | -0.150 |

   Banelings cost about a quarter of their real price, and the cancel loops paid for ever.
   arch4 trained on the same reward.
2. **Attacks could target our own units** (`hannibal/command_net.py`, `_OWN_TARGET_OK`). Units do
   obey such an order. ATTACK, Corrosive Bile and Caustic Spray can't pick our own tokens now.
   None of 320 recordings has such an order.
3. **Updates were too large** (`hannibal/rl5.py`, `KL_STOP`, and `train.toml`). target_kl was checked
   only after a whole epoch, and lr 1e-4 passed it within 2 or 3 of 32 gradient steps. It is now
   checked on every minibatch, with lr 3e-5 and target_kl 0.02.
4. **Tied units gave false probabilities** (`_fallback_log_prob`). When the draw picked nobody, the
   best unit took the order. Larvae tie to within rounding, so training could see another one as
   best: up to a 35 times wrong probability with unchanged weights. The largest error is now about
   1.2 times.

## Crash found in the first hour of the run

The KL stop of fix 3 ended games. The two games share one network, so one game's update can move
the policy past the limit while the other is still being played. That other game's update is then
skipped, which is right, but the log line after it read a value loss that was never set
(`KeyError: 'ppo/value_loss'`). It happened in 3 of the first 84 full updates (81, 97 and 103). Each
ended a game against Medium or MediumHard, uncounted, so the results up to round 33 look slightly
better than they should. Three failures in a row would have ended the whole run.

A skipped update is now logged with how far the policy had moved, and the game goes on. The
statistic `ppo/kl_at_start` tracks that distance for every update.

## Checked and left alone

- PPO's direction: rewarding drone orders raised their probability from 0.078 to 0.153 in one
  update, penalising them lowered it to 0.036.
- 16-bit critic values: advantages correlate 1.000 with 32-bit ones.
- Critic warm-up: Monte Carlo targets did worse on held-out games than the current lambda 0.95.
- Killing neutral rocks, and cancelling eggs, queens or upgrades, pays nothing.

## Guard

`tools/rl_guard.py` (service `starrl-rl-guard`, log `logs/rl_guard.log`) pauses the run when mean
kl_ref over 10 updates passes 0.6 (0.25 if it is also losing), orders pass 1.5 a step or baneling orders 10 a minute over 6
games, or 12 games against VeryEasy, Easy and Medium pass without a win.

Runs: `arch5_speedling1` is the trial on the old reward (do not resume it), `arch5_speedling2` the
corrected one. In-game check: `PYTHONPATH=$PWD SC2PATH=$PWD/StarCraftII python3 tests/reward_check.py`.
