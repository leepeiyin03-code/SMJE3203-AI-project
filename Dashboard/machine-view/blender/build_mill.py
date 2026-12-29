"""Build a simplified CNC vertical mill in Blender and export it for the web twin.

Run headless (no add-on needed):
  blender -b --factory-startup --python build_mill.py

Outputs:
  machine-view/vendor/mill_mesh.json  flat triangle data read by machine_twin.html
  machine-view/models/cnc_mill.glb    the same model as a standard GLB file

Coordinates are written in the three.js convention (Y up, metres) so the
existing anchors and the head/tool/workpiece pivots still line up.
Inside Blender the scene is Z-up, so B() converts each point.
"""
import bpy
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "vendor", "mill_mesh.json")
OUT_GLB = os.path.join(ROOT, "models", "cnc_mill.glb")
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
COLL = bpy.context.scene.collection

# (rgb, metallic, roughness)
MAT_SPEC = {
    "cast":  ((0.22, 0.24, 0.27), 0.40, 0.60),
    "paint": ((0.84, 0.86, 0.85), 0.30, 0.45),
    "steel": ((0.66, 0.69, 0.72), 0.90, 0.30),
    "alu":   ((0.79, 0.81, 0.83), 0.90, 0.35),
    "work":  ((0.49, 0.59, 0.66), 0.20, 0.50),
    "tool":  ((0.75, 0.77, 0.80), 0.95, 0.25),
    "amber": ((0.88, 0.65, 0.15), 0.00, 0.40),
    "red":   ((0.78, 0.21, 0.17), 0.00, 0.35),
    "dark":  ((0.08, 0.09, 0.11), 0.10, 0.70),
}
MATS = {}
for key, (rgb, metal, rough) in MAT_SPEC.items():
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    MATS[key] = m


def B(x, y, z):
    """three.js (Y up) -> Blender (Z up)."""
    return (x, -z, y)


def select_only(o):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


def tag(o, name, group, matkey, bevel=0.0):
    o.name = name
    o.data.materials.clear()
    o.data.materials.append(MATS[matkey])
    o["group"] = group
    o["matkey"] = matkey
    for p in o.data.polygons:
        p.use_smooth = True
    if bevel > 0:
        m = o.modifiers.new("Bevel", 'BEVEL')
        m.width = bevel
        m.segments = 2
        m.limit_method = 'ANGLE'
    return o


def box(name, size, loc, group, matkey, bevel=0.0):
    w, h, d = size                      # three.js sizes (w, h, d)
    bpy.ops.mesh.primitive_cube_add(size=1, location=B(*loc))
    o = bpy.context.active_object
    o.scale = (w, d, h)                 # Blender sizes (w, d, h)
    select_only(o)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return tag(o, name, group, matkey, bevel)


def cyl(name, r, h, loc, group, matkey, verts=28, rot=(0, 0, 0)):
    # rot is in Blender axes: (pi/2, 0, 0) lays a cylinder along three.js +Z
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h,
                                        location=B(*loc), rotation=rot)
    return tag(bpy.context.active_object, name, group, matkey)


def cone_tip(name, r, h, loc, group, matkey):
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r, radius2=0.0, depth=h,
                                    location=B(*loc), rotation=(math.pi, 0, 0))
    return tag(bpy.context.active_object, name, group, matkey)


def ball(name, r, loc, group, matkey):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=14, radius=r,
                                         location=B(*loc))
    return tag(bpy.context.active_object, name, group, matkey)


def bolt_front(name, x, y, z, group):
    # small hex-ish bolt head facing three.js +Z
    cyl(name, 0.03, 0.03, (x, y, z + 0.01), group, "steel", verts=6, rot=(math.pi / 2, 0, 0))


def bolt_top(name, x, y, z, group):
    cyl(name, 0.035, 0.04, (x, y + 0.02, z), group, "steel", verts=6)


# ---------------- static frame ----------------
box("base_casting", (4.4, 0.45, 3.6), (0, 0.225, 0), "static", "cast", 0.04)
box("base_top", (4.0, 0.06, 3.2), (0, 0.48, 0), "static", "steel", 0.01)
box("drip_lip", (4.0, 0.10, 0.06), (0, 0.53, 1.62), "static", "steel", 0.01)
for bx in (-1.9, 1.9):
    for bz in (-1.5, 1.5):
        bolt_top(f"base_bolt_{bx}_{bz}", bx, 0.45, bz, "static")

box("table", (3.1, 0.25, 2.3), (0.2, 0.585, 0.2), "static", "alu", 0.02)
for k, tz in enumerate((-0.65, 0.2, 1.05)):
    box(f"tslot_{k}", (2.9, 0.025, 0.1), (0.2, 0.7125, tz), "static", "dark")

box("column", (0.9, 4.8, 0.9), (-0.9, 2.85, -1.1), "static", "paint", 0.04)
box("column_foot", (1.1, 0.10, 1.1), (-0.9, 0.53, -1.1), "static", "cast", 0.02)
box("column_cap", (1.0, 0.25, 1.0), (-0.9, 5.375, -1.1), "static", "cast", 0.03)
box("motor_top", (0.55, 0.50, 0.55), (-0.9, 5.75, -1.1), "static", "paint", 0.05)
box("rail_left", (0.07, 4.4, 0.07), (-0.45, 2.8, -0.62), "static", "steel", 0.005)
box("rail_right", (0.07, 4.4, 0.07), (-1.35, 2.8, -0.62), "static", "steel", 0.005)
cyl("ball_screw", 0.04, 4.3, (-0.9, 2.8, -1.62), "static", "steel", verts=12)
box("control_panel", (0.12, 1.1, 0.7), (-0.40, 1.6, -1.1), "static", "paint", 0.02)
for k, bz in enumerate((-1.30, -1.10, -0.90)):
    cyl(f"button_{k}", 0.035, 0.04, (-0.33, 1.85, bz), "static",
        "red" if k == 0 else "dark", verts=16, rot=(0, math.pi / 2, 0))
box("bridge_clamp", (0.7, 0.10, 0.28), (0.2, 1.305, 0.2), "static", "steel", 0.01)

# ---------------- workpiece ----------------
box("workpiece", (1.3, 0.55, 1.0), (0.2, 0.98, 0.2), "workpiece", "work", 0.02)

# ---------------- moving head ----------------
box("head_housing", (1.1, 1.0, 1.0), (-0.6, 3.2, -0.2), "head", "paint", 0.06)
box("head_cover", (0.9, 0.78, 0.05), (-0.6, 3.2, 0.325), "head", "steel", 0.01)
for bx in (-0.9, -0.3):
    for by in (2.8, 3.6):
        bolt_front(f"cover_bolt_{bx}_{by}", bx, by, 0.345, "head")
box("carriage_left", (0.20, 0.70, 0.12), (-0.45, 3.0, -0.66), "head", "dark", 0.01)
box("carriage_right", (0.20, 0.70, 0.12), (-1.35, 3.0, -0.66), "head", "dark", 0.01)
cyl("motor_cap", 0.30, 0.60, (-0.6, 3.75, -0.2), "head", "paint", verts=32)
cyl("spindle_body", 0.28, 0.90, (-0.6, 2.25, -0.2), "head", "cast", verts=32)
cyl("spindle_nose", 0.20, 0.20, (-0.6, 1.70, -0.2), "head", "steel", verts=32)
cyl("collet_nut", 0.15, 0.18, (-0.6, 1.53, -0.2), "head", "steel", verts=32)
cyl("coolant_nozzle", 0.02, 0.70, (-0.25, 1.95, 0.05), "head", "steel", verts=12,
    rot=(math.radians(15), 0, 0))
box("sensor_arm", (0.30, 0.08, 0.08), (-0.30, 2.5, -0.2), "head", "steel", 0.01)
box("sensor_bracket", (0.10, 0.20, 0.20), (-0.10, 2.5, -0.2), "head", "steel", 0.01)
ball("sensor", 0.11, (-0.05, 2.5, -0.2), "sensor", "amber")

# Sensor cable, a bezier curve turned into a round tube
cd = bpy.data.curves.new("cable_curve", 'CURVE')
cd.dimensions = '3D'
cd.bevel_depth = 0.011
cd.bevel_resolution = 2
cd.resolution_u = 12
spline = cd.splines.new('BEZIER')
spline.bezier_points.add(1)
for bp, p in zip(spline.bezier_points, [(-0.05, 2.5, -0.2), (-0.9, 1.4, -1.1)]):
    bp.co = B(*p)
    bp.handle_left_type = 'AUTO'
    bp.handle_right_type = 'AUTO'
cable = bpy.data.objects.new("cable", cd)
COLL.objects.link(cable)
select_only(cable)
bpy.ops.object.convert(target='MESH')
tag(cable, "cable", "head", "dark")

# Tool (its colour follows the wear state in the browser)
cyl("tool_shank", 0.07, 1.10, (-0.6, 1.25, -0.2), "tool", "tool", verts=24)
cone_tip("tool_tip", 0.07, 0.12, (-0.6, 0.64, -0.2), "tool", "tool")

# ---------------- export for the browser ----------------
def export_parts():
    dg = bpy.context.evaluated_depsgraph_get()
    parts = []
    tris = 0
    for o in bpy.data.objects:
        if o.type != 'MESH' or "group" not in o:
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        mw = o.matrix_world
        mw3 = mw.to_3x3()
        pos, nor = [], []
        for lt in me.loop_triangles:
            for vi in lt.vertices:
                v = mw @ me.vertices[vi].co
                n = (mw3 @ me.vertices[vi].normal).normalized()
                # Blender (x, y, z) -> three.js (x, z, -y)
                pos += [round(v.x, 4), round(v.z, 4), round(-v.y, 4)]
                nor += [round(n.x, 4), round(n.z, 4), round(-n.y, 4)]
        tris += len(me.loop_triangles)
        ev.to_mesh_clear()
        key = o["matkey"]
        rgb, metal, rough = MAT_SPEC[key]
        parts.append({
            "name": o.name, "group": o["group"], "mat": key,
            "color": [round(c, 3) for c in rgb], "metal": metal, "rough": rough,
            "p": pos, "n": nor,
        })
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"parts": parts}, f, separators=(",", ":"))
    print(f"[mill] wrote {len(parts)} parts, {tris} triangles -> {OUT_JSON}")


export_parts()

bpy.ops.export_scene.gltf(filepath=OUT_GLB, export_format='GLB', use_selection=False,
                          export_apply=True)
print(f"[mill] wrote {OUT_GLB}")
