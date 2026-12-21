# StarRL run 4

The chain started on 20 December 2026 at 09:54 IST as the transient user service `starrl-run4.service`. It uses the local GPU and the SC2 installation in the repo. The service is independent of the initiating terminal. A reboot ends the transient service.

## Progress

```sh
systemctl --user status starrl-run4
tail -f logs/chain_run4.log
```

The JSONL metrics for the first stage live in `checkpoints/arch5/run4/imitation_log.jsonl`. Validation includes `p_first_command`, the average probability of the teacher's first ability on a fixed sample of fresh starts. It measures a single decision. Live games determine readiness for PPO.

## Stages

1. Train from fresh weights on the existing demonstration ring. Sample 10% of batches at frame zero, 20% in the first three game minutes and the rest across complete games. Hide the teacher identity on 25% of sequences. Keep one style per recurrent sequence. Validate first at update 250 and then every 1,000 updates. Stop after 15 checks without improvement or at 60,000 updates.
2. Collect two rounds of ten DAgger games, capped at twelve game minutes each. Each of five teachers supplies labels from the beginning of a game while the student alone acts. Each teacher observes one corresponding style game and one unconditioned game per round. Store corrections under `data/corrections_run4`. Fine-tune for up to 4,000 updates per round with 30% of batches from accumulated corrections.
3. Rank the initial and two corrected checkpoints by held-out imitation score. Test candidates in that order with teacher identity hidden. Each evaluation plays 20 games per difficulty with a 30-minute limit. The first candidate reaching 19 Easy, 16 Medium, 12 Hard and 6 VeryHard wins becomes `checkpoints/arch5/run4/selected.pt`. If none qualifies, the chain stops before PPO. These are experimental thresholds.
4. Train PPO for up to 3,000 completed games in the new line. Two parallel games use minibatches of 64 steps. The reference penalty decays to zero. Snapshots are spaced 100 games apart to fit local disk capacity, with additional saves on promotion and graceful stop. The new files live under `checkpoints/arch5_run4`, `training_state_arch5_run4.json`, `elo_ratings_arch5_run4.json` and the `arch5_run4` logging experiment.

## Recovery

Check the service and logs before resuming. Avoid starting a second trainer on the same files. For an interrupted imitation stage, running `SC2PATH="$PWD/StarCraftII" python3 pretrain.py` from this repo resumes from the latest saved update. For interrupted PPO after the gate passed, use `SC2PATH="$PWD/StarCraftII" python3 train.py`. Changing the teacher list or order requires separate weights and output paths.

The old line remains under `checkpoints/arch5`. Its final checkpoint is `hannibal_v4.pt` at counter 55, including 26 failed games. Saved copies of the previous configuration, training state and key source files are in `checkpoints/arch5/run3/before_reset`.
