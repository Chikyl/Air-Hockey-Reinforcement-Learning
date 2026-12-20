class_name Puck
extends RigidBody2D

const MAX_SPEED := 1200.0

var radius := 14.0
var _reset_pending := false
var _reset_pos := Vector2.ZERO
var _reset_vel := Vector2.ZERO


func setup(r: float) -> void:
    radius = r
    gravity_scale = 0.0
    lock_rotation = true
    can_sleep = false
    mass = 0.5
    continuous_cd = RigidBody2D.CCD_MODE_CAST_SHAPE
    linear_damp_mode = RigidBody2D.DAMP_MODE_REPLACE
    linear_damp = 0.15
    collision_layer = 2          # puck
    collision_mask = 1 | 4       # walls + mallets
    var mat := PhysicsMaterial.new()
    mat.friction = 0.0
    mat.bounce = 0.45            # Godot adds the bounce of both bodies (capped at 1)
    physics_material_override = mat
    var cs := CollisionShape2D.new()
    var shape := CircleShape2D.new()
    shape.radius = radius
    cs.shape = shape
    add_child(cs)


# Teleporting a RigidBody2D is only safe inside _integrate_forces,
# so reset requests are stored and applied there.
func request_reset(pos: Vector2, vel: Vector2) -> void:
    _reset_pending = true
    _reset_pos = pos
    _reset_vel = vel


func _integrate_forces(state: PhysicsDirectBodyState2D) -> void:
    if _reset_pending:
        _reset_pending = false
        state.transform = Transform2D(0.0, _reset_pos + _table_offset())
        state.linear_velocity = _reset_vel
        state.angular_velocity = 0.0
        return
    state.angular_velocity = 0.0
    if state.linear_velocity.length() > MAX_SPEED:
        state.linear_velocity = state.linear_velocity.limit_length(MAX_SPEED)


## The physics engine reports body transforms in GLOBAL coordinates, but all the game logic works in
## coordinates local to the table. This offset converts between them, so many tables can sit side by side.
func _table_offset() -> Vector2:
    var t := get_parent() as Node2D
    return t.global_position if t != null else Vector2.ZERO


func _draw() -> void:
    draw_circle(Vector2.ZERO, radius, Color(0.1, 0.1, 0.1))
    draw_arc(Vector2.ZERO, radius - 1.0, 0.0, TAU, 32, Color(0.9, 0.9, 0.9), 2.0)
