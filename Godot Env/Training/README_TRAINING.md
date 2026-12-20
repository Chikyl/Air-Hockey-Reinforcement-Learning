# Training (phase 1-2)

## One-time setup
1. In Godot: AssetLib tab -> search "Godot RL Agents" -> Download -> Install (untick LICENSE / README).
   Project -> Project Settings -> Plugins -> enable "Godot RL Agents".
   (The scripts in training/ extend the plugin's AIController2D, so install the plugin first.)
2. Python (use a virtual environment):
       python -m venv venv
       venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Mac/Linux)
       pip install godot-rl
   If Python later says stable_baselines3 is missing: pip install stable-baselines3

## Train live in the editor
1. Open training/train.tscn. Click the Sync node: set Action Repeat to 4 (if you see it), Speed Up 1 for now.
2. Click the root "Train" node: Mode = random.
3. Terminal (project folder):   python training/train_sb3.py --timesteps 300000
4. Back in Godot press F6 (Run Current Scene). You should see 8 tables played by the agent (left) vs random movers (right).
5. Watch ep_rew_mean in the terminal. It should rise well above 0 as the agent learns to hit the puck and score.

## Next phases (same scene)
- Mode = bot, Bot Speed 0.3 -> 0.5 -> 0.8 (continue with --load checkpoints/hockey_final.zip)
- Mode = mixed, then selfplay
- Fade the shaping: Shaping 1.0 -> 0.5 -> 0.0

## If something breaks
- "Invalid get index '0' (on base: 'Array[Node]')": no node is in the AGENT group. Check each table's
  Left/Right Control (Mode = random/bot gives one agent per table).
- Parse errors mentioning AIController2D: the plugin isn't installed / enabled yet.
- Anything else: copy the red error text and send it over.
