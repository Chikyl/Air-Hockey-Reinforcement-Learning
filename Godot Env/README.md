# Air Hockey RL: environment (step 1)

Godot 4.2+ (GDScript). Open Godot -> Import -> select `project.godot` -> press F5.

Controls: blue (left) = WASD. Red (right) = scripted bot by default.
In `main.tscn`, select the Table node and set `Right Control` to HUMAN to play 2-player (arrow keys).

Files
- table.gd  : builds walls/goals, puck, mallets; scoring, timeout, reset, bot, observations
- mallet.gd : velocity-controlled paddle, confined to its half
- puck.gd   : low-friction puck with speed cap and CCD

RL hooks (used in the next step)
- Set both Control exports to EXTERNAL
- table.set_action(side, Vector2(x, y))   # each in [-1, 1], mirrored for side 1
- table.get_obs(side) -> 12 floats
- table.rewards[side], table.done          # valid for the current physics frame

## 3D view (step 2)
- main3d.tscn (main scene) = `Simulation` (hidden 2D physics + game logic + RL hooks) and `View` (3D visuals only).
  The 3D view just copies positions from the simulation each frame. No HUD.
- main.tscn = the same simulation drawn flat in 2D, handy for debugging.
- Keys: WASD = left mallet, C = switch camera (top-down / angled).
- Controllers (Inspector on Simulation): HUMAN, BOT (scripted), RANDOM (untrained agent), EXTERNAL (trained policy).
  Left = HUMAN, right = RANDOM by default. Set both to RANDOM to watch two untrained agents.
- Goals are printed to the Output panel.
- Needs the Forward+ (default) renderer for shadows, SSAO and glow.
