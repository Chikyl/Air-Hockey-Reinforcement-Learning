# Air Hockey RL

A 2-player air hockey game built in **Godot 4**, and a reinforcement-learning pipeline (PPO with snapshot self-play) that trains an AI to play it. The trained policy is exported as a small JSON file of network weights, so you can play against it in the game.

## How it works

**Environment.** The game simulation (800 x 400 table, 20 s episodes) exposes RL hooks through [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents).

| | |
|---|---|
| Observation | 12 floats, mirrored so "my goal" is always on the left: own mallet position and velocity, opponent mallet position and velocity, puck position and velocity |
| Action | 2 continuous values in [-1, 1] (mallet velocity x / y) |
| Reward | +1 for scoring, -1 for conceding, plus shaping that fades to zero during training |
| Serve | After a goal, the side that conceded serves |

**Training.** A PPO learner (Stable-Baselines3) plays the left mallet. Its opponents are frozen snapshots of earlier versions of itself, the live learner, and scripted bots with varied reaction time and aim, sampled so that opponents it is not yet beating appear more often. Training starts can also be random mid-game states, so the agent learns recovery and defence, not just kickoffs.

| Stage | Script | Purpose |
|---|---|---|
| 0. Imitation (optional) | `bc_dagger.py` | Warm start by copying the scripted bot |
| 1. Self-play | `train_selfplay.py` | The main PPO training |
| 2. Pick best snapshot | `pick_best.py` | Choose the strongest model across several bot speeds |
| 3. Evaluate | `eval_panel.py`, `h2h.py` | Fixed opponent panel and model-vs-model matches |
| 4. Export | `export_weights.py` | Write `ai_weights.json` for the game |

Every number in the Results section comes from one shared protocol (`hockey_eval.py`): deterministic actions with shaping off, so each game ends as a win, loss or draw.

## Results

Win / loss rate of the final policy against fixed opponents (deterministic actions, 240-320 games each; the remainder are draws from timeouts or lost pucks). A single evaluation has roughly ±6-10 points of noise.

| Opponent | 5M steps (3 seeds) | 10M steps (2 seeds) |
|---|---|---|
| `bot 0.5` (slow scripted bot) | 78 / 8 | 88 / 8 |
| `bot 0.8` | 65 / 20 | 80 / 12 |
| `bot 1.0` (fastest) | 59 / 26 | 74 / 17 |
| `bot 0.8` from random mid-game starts | 66 / 21 | 74 / 18 |
| `random` | 68 / 5 | 71 / 6 |

Training from 5M to 10M steps helped: for seed 0, the 10M model beat its own 5M version 64.3% / 26.7% / 9.0% (win / loss / draw) over 720 games.

## Demo

<!--
  Add your demo video here, then delete this comment.
  GitHub upload: edit this README on github.com and drag your .mp4 into the editor; it inserts a
  https://github.com/user-attachments/assets/... link that plays inline.
  YouTube: [![Watch the demo](https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
-->

*Demo video coming soon.*

## License

Add a license (for example MIT) and a `LICENSE` file.
