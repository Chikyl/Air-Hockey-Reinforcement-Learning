extends AIController2D
## One RL agent controlling one side of the AirHockeyTable it is a child of.
## It only joins the "AGENT" group (and so only gets trained) when that side is set to EXTERNAL;
## sides driven by RANDOM / BOT / HUMAN are left to the simulation.
##
## Reward = the simulation's win/lose signal (+1 goal, -1 conceded)
##        + optional potential-based shaping (can be faded to 0 with shaping_scale).

@export var side := 0                  # 0 = left, 1 = right
@export var shaping_scale := 1.0       # 0 = pure win/lose reward
@export var w_approach := 0.2          # moving the mallet toward the puck
@export var w_progress := 0.3          # pushing the puck toward the opponent's goal
@export var w_touch := 0.3             # one-off bonus the first time the mallet touches the puck in an episode
@export var w_guard := 0.0             # recovery: while the puck is on the opponent's half, be close to the point that guards our goal (0 = off)
@export var obs_history := false       # also send the previous decision step's observation (12 more floats)

var sim: AirHockeyTable
var _prev_phi := 0.0
var _skip := 2                         # frames to ignore shaping after an episode starts
var _prev_obs := PackedFloat32Array()  # observation of the previous decision step (obs_history)


func _ready() -> void:
    sim = get_parent() as AirHockeyTable
    if sim == null:
        push_error("training_agent.gd must be a child of the Simulation (AirHockeyTable) node")
        return
    var ctl: int = sim.left_control if side == 0 else sim.right_control
    if ctl == AirHockeyTable.Controller.EXTERNAL:
        add_to_group("AGENT")
        init(sim)
    else:
        remove_from_group("AGENT")     # some plugin versions add it automatically
        set_physics_process(false)


func _physics_process(_delta: float) -> void:
    if sim == null or sim.puck == null or sim.mallets.size() < 2:
        return
    if needs_reset:
        reset()                        # clears the controller's flags; the simulation resets itself
    reward += sim.rewards[side]
    if sim.done:
        done = true
        needs_reset = true
        _skip = 2
        _prev_obs = PackedFloat32Array()
        return
    if _skip > 0:
        _skip -= 1
        _prev_phi = _potential()
        return
    if shaping_scale > 0.0:
        if sim.touched_now[side]:
            reward += shaping_scale * w_touch
        var phi := _potential()
        reward += shaping_scale * (phi - _prev_phi)
        _prev_phi = phi


# Potential Phi(s): closer to the puck is better, puck nearer the opponent's goal is better.
# Using the *difference* of a potential never changes which policy is optimal.
func _potential() -> float:
    var o := sim.get_obs(side)
    var dist := Vector2(o[8] - o[0], o[9] - o[1]).length()
    var away := clampf(o[8] / 0.2, 0.0, 1.0) if w_guard > 0.0 else 0.0
    # with the recovery term on, the approach pull fades out as the puck crosses to the opponent's half, so the two
    # terms no longer cancel each other there (before: net pull home was only w_guard - w_approach)
    var phi := -w_approach * (1.0 - away) * dist + w_progress * o[8]
    if w_guard > 0.0:
        # guard point: 90 px in front of our goal (x = -(400-90)/400), level with the puck but inside the goal's width.
        # The weight fades in as the puck crosses to the opponent's half, so there is no jump at the centre line.
        var guard_point := Vector2(-0.775, clampf(o[9], -0.4, 0.4))
        phi -= w_guard * away * Vector2(o[0], o[1]).distance_to(guard_point)
    return phi


# ---- the four methods Godot RL Agents asks for ------------------------------

func get_obs() -> Dictionary:
    var cur := sim.get_obs(side)
    if not obs_history:
        return {"obs": Array(cur)}
    var prev := _prev_obs if _prev_obs.size() == cur.size() else cur   # first step of an episode: no past yet
    _prev_obs = cur
    return {"obs": Array(cur) + Array(prev)}


func get_reward() -> float:
    return reward


func get_action_space() -> Dictionary:
    return {"move": {"size": 2, "action_type": "continuous"}}


func set_action(action) -> void:
    sim.set_action(side, Vector2(action["move"][0], action["move"][1]))
