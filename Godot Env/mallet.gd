class_name Mallet
extends RigidBody2D

const MAX_SPEED := 700.0
const MAX_ACCEL := 8000.0

var radius := 28.0
var color := Color.WHITE
var target_velocity := Vector2.ZERO   # set by the table every physics frame
var bounds := Rect2()                 # region this mallet may move in
var corner_radius := 0.0              # rounded table corners the mallet must stay clear of
var half_extent := Vector2.ZERO       # half size of the table
var _reset_pending := false
var _reset_pos := Vector2.ZERO
var _reset_vel := Vector2.ZERO


func setup(r: float, area: Rect2, c: Color) -> void:
    radius = r
    bounds = area
    color = c
    gravity_scale = 0.0
    lock_rotation = true
    can_sleep = false
    mass = 5.0
    continuous_cd = RigidBody2D.CCD_MODE_CAST_SHAPE
    linear_damp_mode = RigidBody2D.DAMP_MODE_REPLACE
    linear_damp = 0.0
    collision_layer = 4          # mallets
    collision_mask = 2           # only collide with the puck
    var mat := PhysicsMaterial.new()
    mat.friction = 0.0
    mat.bounce = 0.4
    physics_material_override = mat
    var cs := CollisionShape2D.new()
    var shape := CircleShape2D.new()
    shape.radius = radius
    cs.shape = shape
    add_child(cs)


func request_reset(pos: Vector2, vel := Vector2.ZERO) -> void:
    _reset_pending = true
    _reset_pos = pos
    _reset_vel = vel        # optional: training starts with a moving mallet (see table.gd _place_random_state)


func _integrate_forces(state: PhysicsDirectBodyState2D) -> void:
    var off := _table_offset()
    if _reset_pending:
        _reset_pending = false
        state.transform = Transform2D(0.0, _reset_pos + off)
        state.linear_velocity = _reset_vel
        state.angular_velocity = 0.0
        return

    # Accelerate toward the commanded velocity (limited acceleration = smoother, fairer play)
    var v := state.linear_velocity.move_toward(target_velocity, MAX_ACCEL * state.step)

    # Keep the mallet inside its half of the table
    var pos := state.transform.origin - off
    var lo := bounds.position
    var hi := bounds.end
    if pos.x <= lo.x and v.x < 0.0:
        v.x = 0.0
    if pos.x >= hi.x and v.x > 0.0:
        v.x = 0.0
    if pos.y <= lo.y and v.y < 0.0:
        v.y = 0.0
    if pos.y >= hi.y and v.y > 0.0:
        v.y = 0.0
    var clamped := pos.clamp(lo, hi)

    # ...and clear of the rounded table corners
    if corner_radius > 0.0:
        var lim := corner_radius - radius
        for sx in [-1.0, 1.0]:
            for sy in [-1.0, 1.0]:
                var cc := Vector2(sx * (half_extent.x - corner_radius), sy * (half_extent.y - corner_radius))
                var rel := clamped - cc
                if rel.x * sx > 0.0 and rel.y * sy > 0.0 and rel.length() > lim:
                    var dir := rel.normalized()
                    clamped = cc + dir * lim
                    var vn := v.dot(dir)
                    if vn > 0.0:
                        v -= dir * vn

    state.linear_velocity = v
    state.angular_velocity = 0.0
    if clamped != pos:
        state.transform = Transform2D(0.0, clamped + off)


## The physics engine reports body transforms in GLOBAL coordinates, but all the game logic works in
## coordinates local to the table. This offset converts between them, so many tables can sit side by side.
func _table_offset() -> Vector2:
    var t := get_parent() as Node2D
    return t.global_position if t != null else Vector2.ZERO


func _draw() -> void:
    draw_circle(Vector2.ZERO, radius, color)
    draw_circle(Vector2.ZERO, radius * 0.55, color.lightened(0.35))
