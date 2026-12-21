# Run 4 checkpoint comparison, 20 December 2026

The evening evaluation finished at 20:35 IST. On 21 December all six best and latest files loaded into the student network. The main training checkpoint at `checkpoints/arch5/run4/imitation_latest.pt` contains update 23,000 and AdamW state. The best baseline came from update 18,000. The evening experiments used separate folders under `checkpoints/arch5/run4/evening`. Neither replaced the baseline.

| Candidate | Best update | Held-out score ↓ | Easy wins | Medium wins | Hard wins | VeryHard wins | W–D–L | Pool first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](base18.jsonl) | 18,000 | 2.2952 | 2 | 2 | 0 | 0 | 4–1–7 | 4/12 |
| [Standard correction](after1.jsonl) | 4,000 | 2.3261 | 2 | 0 | 0 | 0 | 2–0–10 | 12/12 |
| [Light correction](after2.jsonl) | 750 | 2.2720 | 0 | 3 | 0 | 0 | 3–0–9 | 12/12 |

Each difficulty used three unconditioned games with a 30-minute limit. Terran on AutomatonLE, Zerg on CatalystLE and Protoss on AcidPlantLE used policy seeds 2026, 2027 and 2028 respectively. Opponent builds were random. This small comparison cannot establish a ranking or replace the 80-game evaluation before PPO. No PPO started.

Both experiments began from update 18,000 with the same ten student games labeled by five teachers. The standard run in dagger1 used 30% correction batches and learning rate 0.00005 for 4,000 updates. The independent light run in dagger2 used 10% and 0.00001 for 1,000 updates.

## Opening diagnosis

In six pairs of openings against Terran on AutomatonLE using seeds 2026–2031, Ravager All-in and Roach Timing chose the same first structure in [five baseline pairs](paired18.jsonl). The [standard correction](paired1.jsonl) opened Pool first in 12/12 trials and the [light correction](paired2.jsonl) in 11/12.

The [label audit](opening_labels.txt) counts the first 672 steps per game. Of 397 Pool labels across ten correction games, 375 occurred two steps after the previous Pool request in that game. The 165 original training games had 165 Pool labels and zero such repeats. These counts track ability identity only. They suggest repeated teacher requests may dominate learning when the student delays construction. Test downweighting repeated requests before collecting more data. Keep the baseline as the comparison point.

Reproduce the audit with `python3 -m tools.opening_labels data/demos data/run4_evening/1`. Run `python3 -m tools.student_benchmark --help` for live test options.
