class_name AirHockeyTable
extends Node2D
## Self-contained air hockey environment. Builds its own walls, puck and mallets,
## so you can drop many copies into a scene for parallel training.
##
## Sides: 0 = left player (blue), 1 = right player (red).
## Observations and actions are MIRRORED for side 1, so one policy can play both sides.

signal goal_scored(scorer: int)
signal episode_ended(reason: String)

enum Controller { HUMAN, BOT, EXTERNAL, RANDOM, IDLE }   # IDLE = stands still (used by the "chase" training stage)

@export var width := 800.0
@export var height := 400.0
@export var goal_width := 160.0
@export var episode_seconds := 20.0
@export var left_control: Controller = Controller.HUMAN     # WASD
@export var right_control: Controller = Controller.RANDOM   # untrained agent = random moves (BOT = scripted, HUMAN = arrow keys)
@export var auto_reset := true
@export var corner_radius := 70.0              # rounded inner corners (px), matches the 3D view
@export var random_hold := 0.12                # seconds each random action is held (RANDOM controller)
@export var print_goals := true                # print the score to the Output panel on every goal
@export var goal_pause := 0.8                    # calm seconds after a goal (set 0 for training)
@export_range(0.2, 1.0) var bot_speed := 0.55    # fraction of max mallet speed (1.0 = very hard)
@export var bot_error := 35.0                    # bot aim error in px, re-rolled every 0.3 s
@export var chase_mode := false                 # training stage 1: puck starts STILL on the left half; reaching it and hitting it forward = win
@export var chase_seconds := 8.0                # episode length in chase mode (no hit by then = draw)
@export var chase_hit_speed := 150.0            # puck speed (px/s) that counts as a real hit in chase mode
@export var loser_serves := true                 # after a goal the puck starts on the loser's half, so only the loser can start the round (timeouts and the first round: centre)
@export var serve_offset := 50.0                 # px past the centre line toward the loser (the winner's mallet cannot reach it)
@export var serve_y_error := 30.0                # px, random sideways error of the serve spot
@export var serve_drift := 0.04                  # max slow SIDEWAYS drift speed of the served puck, as a share of the puck's top speed
@export var serve_random := false                # training only: wider serve spots (still on the conceding side); see near_frac
@export var random_frac := 0.4                   # with serve_random: share of rounds that start from a FULLY random mid-game state (puck anywhere, usually moving; both mallets anywhere on their halves)
@export var near_frac := 0.5                     # with serve_random: of the remaining rounds, the share with a wider serve spot (still on the conceding side); the rest is the normal serve

const WALL_T := 40.0
const PUCK_R := 14.0
const MALLET_R := 28.0

var puck: Puck
var mallets: Array[Mallet] = []
var actions: Array[Vector2] = [Vector2.ZERO, Vector2.ZERO]  # world-frame, each component in [-1, 1]
var score := [0, 0]
var rewards := [0.0, 0.0]   # filled for the current physics frame
var touched_now := [false, false]   # true on the frame a mallet FIRST touches the puck in this episode (for shaping only)
var _touched_ep := [false, false]
var done := false           # true on the frame an episode ends
var elapsed := 0.0
var _label: Label
var frozen := false
var _pause_left := 0.0
var _serve_dir := 0.0
var _bot_noise: Array[Vector2] = [Vector2.ZERO, Vector2.ZERO]
var _noise_timer := 0.0
var _rand_timer := [0.0, 0.0]
var _rand_action: Array[Vector2] = [Vector2.ZERO, Vector2.ZERO]


func _ready() -> void:
    _build_walls()

    puck = Puck.new()
    puck.setup(PUCK_R)
    add_child(puck)

    for side in 2:
        var m := Mallet.new()
        m.setup(MALLET_R, _mallet_bounds(side), Color.ROYAL_BLUE if side == 0 else Color.CRIMSON)
        m.corner_radius = corner_radius
        m.half_extent = Vector2(width, height) / 2.0
        add_child(m)
        mallets.append(m)

    _label = Label.new()
    _label.position = Vector2(-60.0, -height / 2.0 - 60.0)
    _label.add_theme_font_size_override("font_size", 32)
    add_child(_label)
    _update_label()

    reset()


# ---------------------------------------------------------------- RL-facing API

func reset(serve_dir := 0.0, serve_now := true) -> void:
    elapsed = 0.0
    _touched_ep = [false, false]
    _serve_dir = serve_dir
    if serve_random and not chase_mode and randf() < random_frac:
        _place_random_state()          # training only: mid-game positions, so the agent also learns defence and recovery
        return
    mallets[0].request_reset(Vector2(-width * 0.3, randf_range(-40.0, 40.0)))
    mallets[1].request_reset(Vector2(width * 0.3, randf_range(-40.0, 40.0)))
    if chase_mode:
        _place_chase_puck()
    else:
        _serve()   # puck waits, motionless, at the centre


## The puck waits on the side of whoever conceded the last goal, so only that side can start the round. Lengthwise it is NEVER at the
## centre: it always sits on the conceding side, out of the winner's reach. Sideways (the table's width) it has a small random offset
## and a slow random drift. With no goal behind the round (first round, timeout, puck lost) nobody conceded: a random side is used.
func _serve() -> void:
    var dir := _serve_dir
    if dir == 0.0:
        dir = 1.0 if randf() < 0.5 else -1.0
    if not loser_serves:
        puck.request_reset(Vector2.ZERO, Vector2.ZERO)     # old behaviour: motionless at the exact centre
        return
    var pos := Vector2(dir * serve_offset * randf_range(0.8, 1.2), randf_range(-serve_y_error, serve_y_error))
    var vy := randf_range(-serve_drift, serve_drift) * Puck.MAX_SPEED          # sideways drift only: the puck never creeps toward the centre
    if serve_random and randf() < near_frac:
        # training only: a wider spread of serves, still on the conceding side (further back, further to the side, sometimes faster sideways)
        pos = Vector2(dir * randf_range(serve_offset * 0.8, width * 0.2), randf_range(-height * 0.3, height * 0.3))
        vy = randf_range(-0.3, 0.3) * Puck.MAX_SPEED if randf() < 0.5 else 0.0
    puck.request_reset(pos, Vector2(0.0, vy))


## Training only: a random mid-game state. Both mallets go anywhere on their own half (kept away from the rounded corners), moving 60% of the time,
## the puck goes anywhere not touching a mallet and is moving 80% of the time. The normal kickoff is still used for the rest
## of the episodes and always in evaluation.
func _place_random_state() -> void:
    var spots: Array[Vector2] = []
    for side in 2:
        var b := _mallet_bounds(side).grow(-45.0)
        var m := Vector2(randf_range(b.position.x, b.end.x), randf_range(b.position.y, b.end.y))
        spots.append(m)
        var mv := Vector2.ZERO
        if randf() < 0.6:              # most of the time the mallets are already moving, like mid-game
            mv = Vector2.from_angle(randf() * TAU) * randf_range(0.0, 0.6) * Mallet.MAX_SPEED
        mallets[side].request_reset(m, mv)
    var pos := Vector2.ZERO
    for i in 20:
        pos = Vector2(randf_range(-width * 0.42, width * 0.42), randf_range(-height * 0.38, height * 0.38))
        if pos.distance_to(spots[0]) > PUCK_R + MALLET_R + 10.0 and pos.distance_to(spots[1]) > PUCK_R + MALLET_R + 10.0:
            break
        pos = Vector2.ZERO             # no free spot found in 20 tries: fall back to the centre (never inside a mallet)
    var vel := Vector2.ZERO
    if randf() < 0.8:
        vel = Vector2.from_angle(randf() * TAU) * randf_range(0.0, 0.7) * Puck.MAX_SPEED
    puck.request_reset(pos, vel)


## Chase stage: a motionless puck somewhere on the left (agent) half, away from the mallet's start spot.
func _place_chase_puck() -> void:
    var pos := Vector2.ZERO
    for i in 10:
        pos = Vector2(randf_range(-width * 0.38, -50.0), randf_range(-height * 0.36, height * 0.36))
        if pos.distance_to(Vector2(-width * 0.3, 0.0)) > 90.0:
            break
    puck.request_reset(pos, Vector2.ZERO)


## Freeze / unfreeze the whole game (used by the match HUD at game over).
func set_frozen(f: bool) -> void:
    frozen = f
    puck.freeze = f
    for m in mallets:
        m.freeze = f


## Call from your agent controller. `a` is in the agent's own (mirrored) frame.
func set_action(side: int, a: Vector2) -> void:
    var s := 1.0 if side == 0 else -1.0
    actions[side] = Vector2(a.x * s, a.y).clamp(Vector2(-1.0, -1.0), Vector2(1.0, 1.0))


## 12 floats, normalized to roughly [-1, 1], mirrored so "my goal" is always on the left.
func get_obs(side: int) -> PackedFloat32Array:
    var s := 1.0 if side == 0 else -1.0
    var hw := width / 2.0
    var hh := height / 2.0
    var me := mallets[side]
    var opp := mallets[1 - side]
    return PackedFloat32Array([
        me.position.x * s / hw, me.position.y / hh,
        me.linear_velocity.x * s / Mallet.MAX_SPEED, me.linear_velocity.y / Mallet.MAX_SPEED,
        opp.position.x * s / hw, opp.position.y / hh,
        opp.linear_velocity.x * s / Mallet.MAX_SPEED, opp.linear_velocity.y / Mallet.MAX_SPEED,
        puck.position.x * s / hw, puck.position.y / hh,
        puck.linear_velocity.x * s / Puck.MAX_SPEED, puck.linear_velocity.y / Puck.MAX_SPEED,
    ])


# ---------------------------------------------------------------- game loop

func _physics_process(delta: float) -> void:
    rewards = [0.0, 0.0]
    touched_now = [false, false]
    done = false
    if frozen:
        for m in mallets:
            m.target_velocity = Vector2.ZERO
        return
    _update_noise(delta)
    _update_actions()
    for side in 2:
        mallets[side].target_velocity = actions[side] * Mallet.MAX_SPEED

    if _pause_left > 0.0:
        _pause_left -= delta
        if _pause_left <= 0.0:
            _serve()
        return

    elapsed += delta
    var p := puck.position
    var hw := width / 2.0
    var hh := height / 2.0
    _check_touch()

    if chase_mode and _is_forward_hit():
        rewards[0] = 1.0
        _end_episode("hit")
    elif absf(p.x) > hw + PUCK_R and absf(p.y) < goal_width / 2.0:
        _on_goal(1 if p.x < 0.0 else 0)   # puck in the left goal -> right player scored
    elif absf(p.x) > hw + 120.0 or absf(p.y) > hh + 120.0:
        _end_episode("puck_lost")
    elif elapsed >= (chase_seconds if chase_mode else episode_seconds):
        _end_episode("timeout")


## Marks the first moment each mallet touches the puck in an episode (the agent uses it for a small shaping bonus).
func _check_touch() -> void:
    for side in 2:
        if _touched_ep[side]:
            continue
        if puck.position.distance_to(mallets[side].position) <= PUCK_R + MALLET_R + 3.0:
            _touched_ep[side] = true
            touched_now[side] = true


## Chase stage success: the puck (which starts motionless, with an idle opponent) is now moving forward fast.
## Only our mallet can have given it that speed. Do NOT test the mallet-puck distance here: after a hard strike the
## puck has already travelled on by the time this runs (about 15 px per physics tick at 900 px/s), so a distance
## check misses exactly the fast hits and lets the puck bounce back into our own goal.
func _is_forward_hit() -> bool:
    if elapsed < 0.1:   # ignore the first frames: the reset teleport may not have been applied yet
        return false
    return puck.linear_velocity.length() >= chase_hit_speed and puck.linear_velocity.x > 0.0


func _on_goal(scorer: int) -> void:
    score[scorer] += 1
    if print_goals:
        print("Goal!  left %d : %d right" % [score[0], score[1]])
    rewards[scorer] = 1.0
    rewards[1 - scorer] = -1.0
    _update_label()
    goal_scored.emit(scorer)
    _end_episode("goal", 1.0 if scorer == 0 else -1.0)


func _end_episode(reason: String, serve_dir := 0.0) -> void:
    done = true
    episode_ended.emit(reason)
    if auto_reset:
        if goal_pause > 0.0:
            reset(serve_dir, false)
            _pause_left = goal_pause
        else:
            reset(serve_dir)


func _update_actions() -> void:
    for side in 2:
        var c: int = left_control if side == 0 else right_control
        match c:
            Controller.HUMAN:
                actions[side] = _human_action(side)
            Controller.BOT:
                actions[side] = _bot_action(side)
            Controller.RANDOM:
                actions[side] = _random_action(side)
            Controller.IDLE:
                actions[side] = Vector2.ZERO
            # Controller.EXTERNAL: actions are written by set_action()


func _human_action(side: int) -> Vector2:
    var k: Array = [KEY_A, KEY_D, KEY_W, KEY_S] if side == 0 else [KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN]
    var v := Vector2(
        float(Input.is_key_pressed(k[1])) - float(Input.is_key_pressed(k[0])),
        float(Input.is_key_pressed(k[3])) - float(Input.is_key_pressed(k[2])))
    return v.limit_length(1.0)


## Deliberately simple scripted opponent: guard the goal, and when the puck is on
## its side, line up behind it and then strike.
func _bot_action(side: int) -> Vector2:
    var sgn := -1.0 if side == 0 else 1.0          # +x direction of this side's own goal
    var m := mallets[side]
    var p := puck.position
    var hw := width / 2.0
    var target: Vector2
    if p.x * sgn > 0.0:
        var cd := PUCK_R + MALLET_R
        var behind := p + Vector2(sgn * (cd + 6.0), 0.0)
        var ahead := (m.position.x - p.x) * -sgn         # > 0: the mallet is on the opponent's side of the puck
        var rel_y := m.position.y - p.y
        if ahead > -0.5 * cd:
            # Wrong side of the puck. Heading straight for `behind` would drive through the puck and push it
            # toward our own goal, so go around it: pick a lane beside it (the side with room), slide out of
            # its way first if we are close to its line, then continue to a waypoint beside-and-behind it.
            var lane := signf(rel_y) if absf(rel_y) > 4.0 else (1.0 if p.y <= 0.0 else -1.0)
            if absf(p.y + lane * (cd + 24.0)) > height / 2.0 - MALLET_R:
                lane = -lane
            var lane_y := p.y + lane * (cd + 24.0)
            target = Vector2(m.position.x, lane_y) if absf(rel_y) < cd + 14.0 else Vector2(behind.x, lane_y)
        else:
            var aligned := absf(rel_y) < 18.0
            target = p if aligned else behind
    else:
        var gh := goal_width / 2.0
        target = Vector2(sgn * (hw - 90.0), clampf(p.y, -gh, gh))
    target += _bot_noise[side]
    return ((target - m.position) / 30.0).limit_length(1.0) * bot_speed


## Untrained policy: a new uniformly random action every `random_hold` seconds.
func _random_action(side: int) -> Vector2:
    _rand_timer[side] -= get_physics_process_delta_time()
    if _rand_timer[side] <= 0.0:
        _rand_timer[side] = random_hold
        _rand_action[side] = Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0))
    return _rand_action[side]


func _update_noise(delta: float) -> void:
    _noise_timer -= delta
    if _noise_timer <= 0.0:
        _noise_timer = 0.3
        for s in 2:
            _bot_noise[s] = Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0)) * bot_error


# ---------------------------------------------------------------- construction & drawing

func _mallet_bounds(side: int) -> Rect2:
    var hw := width / 2.0
    var hh := height / 2.0
    var r := MALLET_R
    var x0 := -hw + r if side == 0 else r
    return Rect2(Vector2(x0, -hh + r), Vector2(hw - 2.0 * r, height - 2.0 * r))


func _build_walls() -> void:
    var body := StaticBody2D.new()
    body.collision_layer = 1
    body.collision_mask = 0
    var mat := PhysicsMaterial.new()
    mat.friction = 0.0
    mat.bounce = 0.5
    body.physics_material_override = mat
    add_child(body)

    var hw := width / 2.0
    var hh := height / 2.0
    var seg := (height - goal_width) / 2.0   # length of each end-wall segment beside a goal
    _add_rect(body, Vector2(0.0, -hh - WALL_T / 2.0), Vector2(width + 2.0 * WALL_T, WALL_T))
    _add_rect(body, Vector2(0.0, hh + WALL_T / 2.0), Vector2(width + 2.0 * WALL_T, WALL_T))
    for sx in [-1.0, 1.0]:
        for sy in [-1.0, 1.0]:
            var cy: float = sy * (goal_width / 2.0 + seg / 2.0)
            _add_rect(body, Vector2(sx * (hw + WALL_T / 2.0), cy), Vector2(WALL_T, seg))
            _add_corner(body, sx, sy)


## Rounded inner corner: the solid region between the square corner and a quarter circle.
func _add_corner(body: StaticBody2D, sx: float, sy: float) -> void:
    var hw := width / 2.0
    var hh := height / 2.0
    var c := corner_radius
    var center := Vector2(sx * (hw - c), sy * (hh - c))
    var pts := PackedVector2Array([Vector2(sx * hw, sy * hh)])
    var steps := 10
    for i in steps + 1:
        var a := (PI / 2.0) * float(i) / float(steps)
        pts.append(center + Vector2(sx * cos(a), sy * sin(a)) * c)
    if sx * sy < 0.0:
        pts.reverse()
    var poly := CollisionPolygon2D.new()
    poly.polygon = pts
    body.add_child(poly)


func _add_rect(body: StaticBody2D, center: Vector2, size: Vector2) -> void:
    var cs := CollisionShape2D.new()
    var shape := RectangleShape2D.new()
    shape.size = size
    cs.shape = shape
    cs.position = center
    body.add_child(cs)


func _update_label() -> void:
    _label.text = "%d  :  %d" % [score[0], score[1]]


func _draw() -> void:
    var hw := width / 2.0
    var hh := height / 2.0
    var gh := goal_width / 2.0
    draw_rect(Rect2(-hw, -hh, width, height), Color(0.08, 0.14, 0.2))
    draw_line(Vector2(0.0, -hh), Vector2(0.0, hh), Color(1, 1, 1, 0.3), 2.0)
    draw_arc(Vector2.ZERO, 60.0, 0.0, TAU, 48, Color(1, 1, 1, 0.3), 2.0)
    draw_rect(Rect2(-hw, -hh, width, height), Color(0.8, 0.85, 0.9), false, 4.0)
    draw_line(Vector2(-hw, -gh), Vector2(-hw, gh), Color.ROYAL_BLUE, 8.0)
    draw_line(Vector2(hw, -gh), Vector2(hw, gh), Color.CRIMSON, 8.0)
