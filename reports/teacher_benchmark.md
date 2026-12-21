# StarRL teacher benchmark · 19 December 2026

Six scripted Zerg teachers played the same twelve scenarios in StarCraft II. Each cell below shows the number of wins in three games. The median covers all twelve games for that teacher, measured in game minutes and seconds.

| Teacher | VeryHard | CheatVision | CheatMoney | CheatInsane | Total | Median |
|---|---:|---:|---:|---:|---:|---:|
| speedling_flood | 3 | 3 | 2 | 0 | 8/12 | 8:46 |
| macro_hlb | 2 | 3 | 1 | 0 | 6/12 | 13:32 |
| roach_timing | 3 | 2 | 1 | 0 | 6/12 | 12:14 |
| lategame | 2 | 1 | 1 | 0 | 4/12 | 12:58 |
| ravager_allin | 2 | 1 | 1 | 0 | 4/12 | 11:12 |
| muta_ling_bane | 1 | 0 | 0 | 0 | 1/12 | 11:57 |

## Individual outcomes

W denotes a win, L a loss and T a tie. The [results CSV](teacher_results.csv) includes duration and command counts for each game.

| Difficulty | Race | Build | Map | speedling_flood | macro_hlb | roach_timing | lategame | ravager_allin | muta_ling_bane |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| VeryHard | Terran | Timing | AutomatonLE | W | W | W | W | L | W |
| VeryHard | Zerg | Rush | CatalystLE | W | W | W | W | W | L |
| VeryHard | Protoss | Macro | AcidPlantLE | W | L | W | L | W | L |
| CheatVision | Terran | Rush | CatalystLE | W | W | W | W | W | L |
| CheatVision | Zerg | Macro | AcidPlantLE | W | W | W | L | L | L |
| CheatVision | Protoss | Air | AutomatonLE | W | W | L | L | L | L |
| CheatMoney | Terran | Macro | AcidPlantLE | W | L | L | L | L | L |
| CheatMoney | Zerg | Air | AutomatonLE | W | L | L | L | W | L |
| CheatMoney | Protoss | Timing | CatalystLE | L | W | W | W | L | L |
| CheatInsane | Terran | Air | AutomatonLE | L | L | L | L | L | L |
| CheatInsane | Zerg | Timing | CatalystLE | L | L | L | L | L | L |
| CheatInsane | Protoss | Rush | AcidPlantLE | L | L | L | L | L | L |

## Interpretation

Each scenario ran once per teacher with teacher seed 0, strict command encoding, and a 30-minute game limit. AI decisions and spawn locations may vary. Race, build, map and difficulty vary together. One game per combination cannot establish a reliable matchup win probability or isolate a map effect. The example teacher and trained neural checkpoints were outside this comparison.

The teachers issued 57590 commands. The executor skipped 50 additional commands. SC2 refused 132 orders after batching. The game batches commands before returning refusal counts, so those counts have different denominators.

## Repeat the benchmark

Run from the project root. The command runs sequentially and appends to the output file. Increase `--games` for multiple teacher seeds per scenario.

```sh
SC2PATH=$PWD/StarCraftII python3 -m tools.teacher_benchmark \
    roach_timing macro_hlb lategame speedling_flood ravager_allin muta_ling_bane \
    --matrix --minutes 30 --games 1 --csv repeat.csv
```

## Pretraining recommendation

Try adding `speedling_flood` to the original three teachers in a fresh run. Its two CheatMoney wins came in scenarios where all three original teachers lost. The originals won the Protoss timing scenario that the flood lost. No teacher won a CheatInsane game. Neither `ravager_allin` nor `muta_ling_bane` won a scenario that the other four teachers all lost.

The current arch5 checkpoint has four style embeddings, one for each original teacher and one for no style. A fourth teacher requires five embeddings. To run this experiment, change the following keys in the corresponding sections of `pretrain.toml`. Use separate directories to preserve the original demo ring and checkpoint. Clear the existing `init_from` path because that checkpoint has the old style count.

```toml
[record]
teachers = ["roach_timing", "macro_hlb", "lategame", "speedling_flood"]

[data]
dir = "data/demos_flood"

[imitation]
out_dir = "checkpoints/arch5_flood"
init_from = ""
```

The benchmark did not train a student. Compare student performance on held-out scenarios before adopting this mix.
