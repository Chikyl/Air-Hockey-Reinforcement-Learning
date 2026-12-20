class_name TableView3D
extends Node3D
## Realistic 3D presentation of the 2D air hockey simulation.
## The 2D AirHockeyTable (hidden) still runs the physics; this node builds the table and
## copies puck / mallet positions onto it every frame.
## Mapping: sim (x, y) pixels -> 3D (x, 0, y) centimetres. No HUD, so nothing competes with the board.
##
## Keys: C = switch camera (near top-down <-> angled)

@export var table: AirHockeyTable

const S := 0.01                       # 1 sim pixel = 1 cm
const BLUE := Color(0.10, 0.42, 1.0)
const RED := Color(1.0, 0.12, 0.16)
const RAIL_T := 0.34                  # frame thickness
const RAIL_H := 0.24                  # frame height above the playing surface
const CUSHION := 0.08                 # dark rubber strip along the play area edge

var _w := 0.0
var _h := 0.0
var _gw := 0.0
var _c := 0.0                         # inner corner radius (m)
var _puck_node: Node3D
var _mallet_nodes: Array[Node3D] = []
var _cam: Camera3D
var _alt_view := false

# ------------------------------------------------------------------ shaders

const SURFACE_SHADER := """
shader_type spatial;
uniform vec2 size = vec2(8.0, 4.0);
uniform float crease_r = 1.0;
uniform vec3 base_col : source_color = vec3(0.86, 0.91, 1.0);
uniform vec3 blue : source_color = vec3(0.05, 0.30, 0.95);
uniform vec3 red : source_color = vec3(0.95, 0.10, 0.14);

float stroke(float d, float w) {
    float aa = fwidth(d);
    return 1.0 - smoothstep(w * 0.5 - aa, w * 0.5 + aa, abs(d));
}

void fragment() {
    vec2 p = (UV - 0.5) * size;
    vec3 col = base_col;
    float endd = size.x * 0.5 - abs(p.x);
    col = mix(col, p.x < 0.0 ? blue : red, 0.10 * exp(-endd * 1.6));

    vec2 f = fract(p / 0.2) - 0.5;
    float dd = length(f);
    float aa = fwidth(dd);
    float holes = 1.0 - smoothstep(0.05 - aa, 0.05 + aa, dd);
    col = mix(col, vec3(0.45, 0.50, 0.62), holes * 0.5);

    float centre = stroke(p.x, 0.035);
    float ring1 = stroke(length(p) - 0.62, 0.035);
    float ring2 = stroke(length(p) - 0.55, 0.012);
    col = mix(col, blue, max(centre, max(ring1, ring2)));
    col = mix(col, blue, stroke(length(p - vec2(-size.x * 0.5, 0.0)) - crease_r, 0.04));
    col = mix(col, red, stroke(length(p - vec2(size.x * 0.5, 0.0)) - crease_r, 0.04));

    ALBEDO = col;
    ROUGHNESS = 0.16;
    METALLIC = 0.0;
    SPECULAR = 0.7;
    CLEARCOAT = 0.5;
    CLEARCOAT_ROUGHNESS = 0.06;
}
"""

const WOOD_SHADER := """
shader_type spatial;
uniform vec3 axis = vec3(1.0, 0.0, 0.0);
uniform vec3 light_col : source_color = vec3(0.66, 0.38, 0.18);
uniform vec3 dark_col : source_color = vec3(0.38, 0.19, 0.08);
uniform float plank_w = 0.0;
uniform float rough = 0.35;
uniform float coat = 0.6;
varying vec3 wpos;

float hash21(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
               mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}

void vertex() {
    wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
    vec3 ax = normalize(axis);
    float along = dot(wpos, ax);
    vec3 perp = wpos - along * ax;
    float v = perp.x + perp.y + perp.z;
    float tint = 1.0;
    float seam = 0.0;
    if (plank_w > 0.0) {
        float id = floor(v / plank_w);
        along += hash21(vec2(id, 3.7)) * 15.0;
        tint = 0.82 + 0.3 * hash21(vec2(id, 1.3));
        float fr = fract(v / plank_w);
        seam = 1.0 - smoothstep(0.0, 0.025, min(fr, 1.0 - fr));
    }
    float g = vnoise(vec2(along * 2.0, v * 70.0)) * 0.6 + vnoise(vec2(along * 7.0, v * 190.0)) * 0.4;
    float rings = 0.5 + 0.5 * sin(v * 60.0 + g * 6.0 + vnoise(vec2(along * 0.6, v * 8.0)) * 8.0);
    float t = clamp(mix(g, rings, 0.55), 0.0, 1.0);
    vec3 col = mix(dark_col, light_col, t) * tint;
    col *= 1.0 - seam * 0.6;
    ALBEDO = col;
    ROUGHNESS = rough;
    CLEARCOAT = coat;
    CLEARCOAT_ROUGHNESS = 0.15;
}
"""

const NET_SHADER := """
shader_type spatial;
void fragment() {
    vec2 uv = UV * vec2(10.0, 24.0);
    vec2 d = vec2(uv.x + uv.y, uv.x - uv.y);
    vec2 g = abs(fract(d) - 0.5);
    float strand = smoothstep(0.40, 0.5, max(g.x, g.y));
    ALBEDO = mix(vec3(0.015), vec3(0.7), strand);
    ROUGHNESS = 0.9;
}
"""


func _ready() -> void:
    if table == null:
        table = get_node_or_null("../Simulation") as AirHockeyTable
    if table == null:
        push_error("TableView3D: could not find the Simulation node (expected at ../Simulation)")
        return
    _w = table.width * S
    _h = table.height * S
    _gw = table.goal_width * S
    _c = table.corner_radius * S
    _build_environment()
    _build_floor()
    _build_table()
    _build_pieces()
    _build_camera()


func _process(_delta: float) -> void:
    if table == null or table.puck == null or table.mallets.size() < 2:
        return
    _puck_node.position = Vector3(table.puck.position.x * S, 0.0, table.puck.position.y * S)
    for i in 2:
        var p := table.mallets[i].position
        _mallet_nodes[i].position = Vector3(p.x * S, 0.0, p.y * S)


func _unhandled_input(event: InputEvent) -> void:
    if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_C:
        _alt_view = not _alt_view
        _set_camera()


# ------------------------------------------------------------------ environment

func _build_environment() -> void:
    var sky_mat := ProceduralSkyMaterial.new()
    sky_mat.sky_top_color = Color(0.55, 0.66, 0.85)
    sky_mat.sky_horizon_color = Color(0.85, 0.82, 0.78)
    sky_mat.ground_horizon_color = Color(0.7, 0.55, 0.4)
    sky_mat.ground_bottom_color = Color(0.4, 0.28, 0.18)
    var sky := Sky.new()
    sky.sky_material = sky_mat

    var env := Environment.new()
    env.background_mode = Environment.BG_SKY
    env.sky = sky
    env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
    env.ambient_light_energy = 0.7
    env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
    env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
    env.ssao_enabled = true
    env.ssao_radius = 0.6
    env.ssao_intensity = 1.6
    env.glow_enabled = true       # only the bright neon strips pass the threshold
    env.glow_intensity = 0.9
    env.glow_bloom = 0.0
    env.glow_hdr_threshold = 1.7
    var we := WorldEnvironment.new()
    we.environment = env
    add_child(we)

    var sun := DirectionalLight3D.new()
    sun.rotation_degrees = Vector3(-68.0, -25.0, 0.0)
    sun.light_color = Color(1.0, 0.96, 0.9)
    sun.light_energy = 1.0
    sun.shadow_enabled = true
    sun.shadow_blur = 1.6
    sun.directional_shadow_max_distance = 25.0
    add_child(sun)

    var fill := DirectionalLight3D.new()
    fill.rotation_degrees = Vector3(-50.0, 150.0, 0.0)
    fill.light_energy = 0.25
    add_child(fill)


func _build_floor() -> void:
    var mat := _wood(Vector3(1, 0, 0), Color(0.72, 0.45, 0.22), Color(0.46, 0.25, 0.11), 0.2, 0.5, 0.3)
    _box(self, Vector3(40.0, 0.1, 40.0), Vector3(0.0, -0.675, 0.0), mat)


# ------------------------------------------------------------------ table

func _build_table() -> void:
    var hw := _w / 2.0
    var hh := _h / 2.0
    var wood_x := _wood(Vector3(1, 0, 0))
    var wood_z := _wood(Vector3(0, 0, 1))
    var black := _black()
    var rubber := _solid(Color(0.02, 0.02, 0.025), 0.0, 0.55)

    # wooden body (its sides are the visible apron)
    var body := MeshInstance3D.new()
    body.mesh = _extrude(_rounded_rect(Vector2(hw + RAIL_T, hh + RAIL_T), _c + RAIL_T), -0.625, -0.005)
    body.material_override = wood_x
    add_child(body)

    # playing surface
    var plane := MeshInstance3D.new()
    var pm := PlaneMesh.new()
    pm.size = Vector2(_w, _h)
    plane.mesh = pm
    var sm := ShaderMaterial.new()
    var sh := Shader.new()
    sh.code = SURFACE_SHADER
    sm.shader = sh
    sm.set_shader_parameter("size", Vector2(_w, _h))
    sm.set_shader_parameter("crease_r", _gw * 0.62)
    plane.material_override = sm
    add_child(plane)

    # long rails: wood + rubber cushion + neon strips (blue left, red right)
    var wood_w := RAIL_T - CUSHION
    var long_len := _w - 2.0 * _c
    var strip_len := 1.5
    for sz in [-1.0, 1.0]:
        _box(self, Vector3(long_len, RAIL_H, wood_w), Vector3(0.0, RAIL_H / 2.0, sz * (hh + CUSHION + wood_w / 2.0)), wood_x)
        _box(self, Vector3(long_len, 0.13, CUSHION), Vector3(0.0, 0.065, sz * (hh + CUSHION / 2.0)), rubber)
        var zs: float = sz * (hh + CUSHION + 0.07)
        _box(self, Vector3(strip_len, 0.012, 0.07), Vector3(-hw + _c + 0.15 + strip_len / 2.0, RAIL_H + 0.004, zs), _emissive(BLUE, 3.5))
        _box(self, Vector3(strip_len, 0.012, 0.07), Vector3(hw - _c - 0.15 - strip_len / 2.0, RAIL_H + 0.004, zs), _emissive(RED, 3.5))

    # end rails beside each goal
    var end_len := hh - _c - _gw / 2.0 - 0.09
    var end_cz := _gw / 2.0 + 0.09 + end_len / 2.0
    for sx in [-1.0, 1.0]:
        var team: Color = BLUE if sx < 0.0 else RED
        for sz in [-1.0, 1.0]:
            _box(self, Vector3(wood_w, RAIL_H, end_len), Vector3(sx * (hw + CUSHION + wood_w / 2.0), RAIL_H / 2.0, sz * end_cz), wood_z)
            _box(self, Vector3(CUSHION, 0.13, end_len), Vector3(sx * (hw + CUSHION / 2.0), 0.065, sz * end_cz), rubber)
            _box(self, Vector3(0.07, 0.012, end_len - 0.12), Vector3(sx * (hw + CUSHION + 0.07), RAIL_H + 0.004, sz * end_cz), _emissive(team, 3.5))
        _build_goal(sx, team)

    # black rounded corner caps (quarter rings concentric with the rounded playing area)
    for sx in [-1.0, 1.0]:
        for sz in [-1.0, 1.0]:
            var mi := MeshInstance3D.new()
            mi.mesh = _cap_mesh(sx, sz)
            mi.material_override = black
            add_child(mi)

func _build_goal(sx: float, team: Color) -> void:
    var hw := _w / 2.0
    var glow := _emissive(team.lerp(Color.WHITE, 0.35), 2.6)
    var depth := RAIL_T - 0.09

    # dark net on the floor of the goal pocket
    var net := MeshInstance3D.new()
    var pm := PlaneMesh.new()
    pm.size = Vector2(depth, _gw)
    net.mesh = pm
    net.position = Vector3(sx * (hw + depth / 2.0), 0.012, 0.0)
    var nm := ShaderMaterial.new()
    var ns := Shader.new()
    ns.code = NET_SHADER
    nm.shader = ns
    net.material_override = nm
    add_child(net)

    # glowing U-shaped goal frame
    for sz in [-1.0, 1.0]:
        _box(self, Vector3(RAIL_T, 0.16, 0.09), Vector3(sx * (hw + RAIL_T / 2.0), 0.08, sz * (_gw / 2.0 + 0.045)), glow)
    _box(self, Vector3(0.09, 0.16, _gw + 0.18), Vector3(sx * (hw + RAIL_T - 0.045), 0.08, 0.0), glow)


## Quarter ring (inner radius = play-area corner radius, outer = + frame thickness).
func _cap_mesh(sx: float, sz: float) -> ArrayMesh:
    var hw := _w / 2.0
    var hh := _h / 2.0
    var center := Vector2(sx * (hw - _c), sz * (hh - _c))
    var r0 := _c
    var r1 := _c + RAIL_T
    var top := RAIL_H + 0.01
    var steps := 18
    var st := SurfaceTool.new()
    st.begin(Mesh.PRIMITIVE_TRIANGLES)
    for i in steps:
        var d0 := Vector2(sx * cos((PI / 2.0) * float(i) / float(steps)), sz * sin((PI / 2.0) * float(i) / float(steps)))
        var d1 := Vector2(sx * cos((PI / 2.0) * float(i + 1) / float(steps)), sz * sin((PI / 2.0) * float(i + 1) / float(steps)))
        var in0 := center + d0 * r0
        var out0 := center + d0 * r1
        var in1 := center + d1 * r0
        var out1 := center + d1 * r1
        var n0 := Vector3(d0.x, 0.0, d0.y)
        var n1 := Vector3(d1.x, 0.0, d1.y)
        # top face
        _tri(st, Vector3(in0.x, top, in0.y), Vector3(out0.x, top, out0.y), Vector3(in1.x, top, in1.y), Vector3.UP, Vector3.UP, Vector3.UP)
        _tri(st, Vector3(in1.x, top, in1.y), Vector3(out0.x, top, out0.y), Vector3(out1.x, top, out1.y), Vector3.UP, Vector3.UP, Vector3.UP)
        # inner wall (faces the playing area)
        _tri(st, Vector3(in0.x, top, in0.y), Vector3(in0.x, 0.0, in0.y), Vector3(in1.x, top, in1.y), -n0, -n0, -n1)
        _tri(st, Vector3(in1.x, top, in1.y), Vector3(in0.x, 0.0, in0.y), Vector3(in1.x, 0.0, in1.y), -n1, -n0, -n1)
        # outer wall
        _tri(st, Vector3(out0.x, top, out0.y), Vector3(out0.x, 0.0, out0.y), Vector3(out1.x, top, out1.y), n0, n0, n1)
        _tri(st, Vector3(out1.x, top, out1.y), Vector3(out0.x, 0.0, out0.y), Vector3(out1.x, 0.0, out1.y), n1, n0, n1)
    return st.commit()


## Outline of a rounded rectangle centred on the origin (convex, counter-clockwise).
func _rounded_rect(half: Vector2, r: float, steps := 16) -> Array[Vector2]:
    var pts: Array[Vector2] = []
    var signs := [Vector2(1, 1), Vector2(-1, 1), Vector2(-1, -1), Vector2(1, -1)]
    for k in 4:
        var sg: Vector2 = signs[k]
        var center := Vector2(sg.x * (half.x - r), sg.y * (half.y - r))
        for i in steps + 1:
            var a: float = (PI / 2.0) * float(k) + (PI / 2.0) * float(i) / float(steps)
            pts.append(center + Vector2(cos(a), sin(a)) * r)
    return pts


## Extrude a convex outline (around the origin) between two heights.
func _extrude(pts: Array[Vector2], y0: float, y1: float) -> ArrayMesh:
    var st := SurfaceTool.new()
    st.begin(Mesh.PRIMITIVE_TRIANGLES)
    var n := pts.size()
    for i in n:
        var p0 := pts[i]
        var p1 := pts[(i + 1) % n]
        _tri(st, Vector3(0.0, y1, 0.0), Vector3(p0.x, y1, p0.y), Vector3(p1.x, y1, p1.y), Vector3.UP, Vector3.UP, Vector3.UP)
        var e := p1 - p0
        var nrm := Vector3(e.y, 0.0, -e.x).normalized()
        if nrm.dot(Vector3(p0.x, 0.0, p0.y)) < 0.0:
            nrm = -nrm
        _tri(st, Vector3(p0.x, y1, p0.y), Vector3(p0.x, y0, p0.y), Vector3(p1.x, y1, p1.y), nrm, nrm, nrm)
        _tri(st, Vector3(p1.x, y1, p1.y), Vector3(p0.x, y0, p0.y), Vector3(p1.x, y0, p1.y), nrm, nrm, nrm)
    return st.commit()


func _tri(st: SurfaceTool, v0: Vector3, v1: Vector3, v2: Vector3, n0: Vector3, n1: Vector3, n2: Vector3) -> void:
    var geo := (v1 - v0).cross(v2 - v0)
    if geo.dot(n0 + n1 + n2) > 0.0:      # keep clockwise winding for the outward normal
        var tv := v1
        v1 = v2
        v2 = tv
        var tn := n1
        n1 = n2
        n2 = tn
    st.set_normal(n0)
    st.add_vertex(v0)
    st.set_normal(n1)
    st.add_vertex(v1)
    st.set_normal(n2)
    st.add_vertex(v2)


# ------------------------------------------------------------------ puck and mallets

func _build_pieces() -> void:
    _puck_node = Node3D.new()
    add_child(_puck_node)
    var pr := AirHockeyTable.PUCK_R * S
    var puck_mat := _solid(Color(0.015, 0.015, 0.02), 0.1, 0.12)
    puck_mat.clearcoat_enabled = true
    puck_mat.clearcoat = 0.8
    _cyl(_puck_node, pr, 0.05, Vector3(0.0, 0.025, 0.0), puck_mat)
    _cyl(_puck_node, pr * 0.62, 0.003, Vector3(0.0, 0.0515, 0.0), _solid(Color(0.6, 0.6, 0.66), 0.9, 0.3))
    var lamp := OmniLight3D.new()
    lamp.light_color = Color(1.0, 0.95, 0.85)
    lamp.light_energy = 0.7
    lamp.omni_range = 1.4
    lamp.position = Vector3(0.0, 0.45, 0.0)
    _puck_node.add_child(lamp)

    for i in 2:
        var n := Node3D.new()
        add_child(n)
        var color: Color = Color(0.05, 0.28, 0.95) if i == 0 else Color(0.9, 0.05, 0.08)
        var r := AirHockeyTable.MALLET_R * S
        var plastic := _plastic(color)
        _cyl(n, r, 0.06, Vector3(0.0, 0.03, 0.0), plastic)                              # base disc
        var rim := MeshInstance3D.new()                                                  # raised rim
        var tm := TorusMesh.new()
        tm.inner_radius = r * 0.76
        tm.outer_radius = r
        rim.mesh = tm
        rim.position = Vector3(0.0, 0.06, 0.0)
        rim.material_override = plastic
        n.add_child(rim)
        var neck := MeshInstance3D.new()
        var cm := CylinderMesh.new()
        cm.top_radius = r * 0.34
        cm.bottom_radius = r * 0.42
        cm.height = 0.13
        neck.mesh = cm
        neck.position = Vector3(0.0, 0.125, 0.0)
        neck.material_override = plastic
        n.add_child(neck)
        var knob := MeshInstance3D.new()
        var sph := SphereMesh.new()
        sph.radius = r * 0.5
        sph.height = r * 0.95
        knob.mesh = sph
        knob.position = Vector3(0.0, 0.235, 0.0)
        knob.material_override = plastic
        n.add_child(knob)
        _mallet_nodes.append(n)


# ------------------------------------------------------------------ camera

func _build_camera() -> void:
    _cam = Camera3D.new()
    _cam.keep_aspect = Camera3D.KEEP_HEIGHT   # fov is vertical
    _cam.fov = 40.0
    add_child(_cam)
    _cam.current = true
    get_viewport().size_changed.connect(_set_camera)
    _set_camera()


## Distance at which the whole table (plus a margin) fits the window, whatever its shape.
func _fit_distance() -> float:
    var vs := get_viewport().get_visible_rect().size
    var aspect := maxf(vs.x / maxf(vs.y, 1.0), 0.1)
    var t := tan(deg_to_rad(_cam.fov * 0.5))
    var half_w := _w / 2.0 + RAIL_T + 0.4
    var half_h := _h / 2.0 + RAIL_T + 0.4
    return maxf(half_h / t, half_w / (t * aspect))


func _set_camera() -> void:
    var d := _fit_distance()
    if _alt_view:
        _cam.look_at_from_position(Vector3(0.0, d * 0.92, d * 0.69), Vector3.ZERO, Vector3.UP)
    else:
        # straight down, table exactly centred (screen-up = -z)
        _cam.look_at_from_position(Vector3(0.0, d, 0.0), Vector3.ZERO, Vector3(0.0, 0.0, -1.0))


# ------------------------------------------------------------------ helpers

func _solid(c: Color, metallic := 0.0, rough := 0.5) -> StandardMaterial3D:
    var m := StandardMaterial3D.new()
    m.albedo_color = c
    m.metallic = metallic
    m.roughness = rough
    return m


func _plastic(c: Color) -> StandardMaterial3D:
    var m := _solid(c, 0.0, 0.14)
    m.clearcoat_enabled = true
    m.clearcoat = 0.9
    m.clearcoat_roughness = 0.08
    return m


func _black() -> StandardMaterial3D:
    var m := _solid(Color(0.025, 0.025, 0.03), 0.0, 0.22)
    m.clearcoat_enabled = true
    m.clearcoat = 0.6
    m.cull_mode = BaseMaterial3D.CULL_DISABLED
    return m


func _emissive(c: Color, energy := 2.0) -> StandardMaterial3D:
    var m := StandardMaterial3D.new()
    m.albedo_color = c
    m.emission_enabled = true
    m.emission = c
    m.emission_energy_multiplier = energy
    return m


func _wood(axis: Vector3, light := Color(0.66, 0.38, 0.18), dark := Color(0.38, 0.19, 0.08), plank := 0.0, rough := 0.35, coat := 0.6) -> ShaderMaterial:
    var m := ShaderMaterial.new()
    var s := Shader.new()
    s.code = WOOD_SHADER
    m.shader = s
    m.set_shader_parameter("axis", axis)
    m.set_shader_parameter("light_col", light)
    m.set_shader_parameter("dark_col", dark)
    m.set_shader_parameter("plank_w", plank)
    m.set_shader_parameter("rough", rough)
    m.set_shader_parameter("coat", coat)
    return m


func _box(parent: Node3D, size: Vector3, pos: Vector3, mat: Material) -> MeshInstance3D:
    var mi := MeshInstance3D.new()
    var bm := BoxMesh.new()
    bm.size = size
    mi.mesh = bm
    mi.position = pos
    mi.material_override = mat
    parent.add_child(mi)
    return mi


func _cyl(parent: Node3D, radius: float, height: float, pos: Vector3, mat: Material) -> MeshInstance3D:
    var mi := MeshInstance3D.new()
    var cm := CylinderMesh.new()
    cm.top_radius = radius
    cm.bottom_radius = radius
    cm.height = height
    mi.mesh = cm
    mi.position = pos
    mi.material_override = mat
    parent.add_child(mi)
    return mi
