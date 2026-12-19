"""Previz in Blender: block a shot with simple jointed figures at real-life size and real-life speed, and render the
two passes the picture is made from.

  python -m filmkit.previz.pv <scene.py> <out dir> [--clay 1,30,60] [--frames 124] [--size 1024x576]
        runs Blender (BLENDER_EXE) in the background on a scene file, with this repo on Blender's Python path
  blender -b --python-use-system-env -P <scene.py> -- <out dir> [--clay ...]    the same, by hand (PYTHONPATH = repo)

Why: for movement shots, design and map the scene in Blender with stick figures first. It does two things a prompt
cannot: SIZE (a figure is 1.8 m with a 23 cm head, a van is 5.4 m, the lens is a real focal length, so heads,
people and rooms keep their proportions) and TIME (a sprint is 5.5 m/s, a door is down in half a second: the action
is keyed at the speed it has in life, where a diffusion take waits and then moves at half speed).

Passes (Cycles on the CPU: the video card stays with ComfyUI):
  depth/####.png  near = white, far = black, in the inverse-depth scale depth estimators give: the control video
                  (previz/pvdepth.py encodes it, previz/pvtake.py drives an H3 take with it)
  clay/####.png   grey figures under a sun, a few frames only: to look at, and the layout for painting a start frame

A scene file imports this and calls: reset(), camera(), box(), figure(), walk_pose()/run_pose(), render().
See previz/example_scene.py. Inside Blender only; outside it this module can only be imported to read it.
"""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

try:                                  # Blender's own modules: present only inside Blender
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = Vector = None

FPS = 24


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    o = {"out": a[0] if a else "//previz", "clay": [1], "frames": 124, "size": (1024, 576)}
    for k, v in zip(a[1::2], a[2::2]):
        if k == "--clay":
            o["clay"] = [int(x) for x in v.split(",")]
        if k == "--frames":
            o["frames"] = int(v)
        if k == "--size":
            o["size"] = tuple(int(x) for x in v.split("x"))
    return o


def opt(name, default, cast=float):
    """A scene's own option after the "--" (e.g. --speed 4.5), or `default`."""
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return cast(a[a.index(name) + 1]) if name in a[:-1] else default


def reset(frames, size):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.fps = FPS
    s.frame_start, s.frame_end = 1, frames
    s.render.resolution_x, s.render.resolution_y = size
    s.render.resolution_percentage = 100
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.render.image_settings.file_format = "PNG"
    if s.world is None:
        s.world = bpy.data.worlds.new("w")
    return s


def camera(loc, look_at, lens=24.0, sensor=36.0):
    cam = bpy.data.cameras.new("cam"); cam.lens, cam.sensor_width = lens, sensor
    cam.clip_start, cam.clip_end = 0.05, 500
    ob = bpy.data.objects.new("cam", cam); bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(look_at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = ob
    return ob


def _link(ob, parent=None):
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def empty(name, loc=(0, 0, 0), parent=None):
    ob = bpy.data.objects.new(name, None); ob.location = loc
    return _link(ob, parent)


_MESH = {}


def _prim(kind):
    if kind not in _MESH:
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1)
        elif kind == "cyl":
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=1, depth=2)
        else:
            bpy.ops.mesh.primitive_cube_add(size=2)
        ob = bpy.context.active_object
        _MESH[kind] = ob.data
        bpy.data.objects.remove(ob)
    return _MESH[kind]


def shape(kind, name, loc, scale, parent=None, rot=(0, 0, 0)):
    """A unit sphere / cylinder / cube scaled to half-sizes `scale` at `loc`."""
    ob = bpy.data.objects.new(name, _prim(kind)); ob.location, ob.scale, ob.rotation_euler = loc, scale, rot
    return _link(ob, parent)


def box(name, centre, size, rot_z=0.0, parent=None):
    return shape("cube", name, centre, (size[0] / 2, size[1] / 2, size[2] / 2), parent, (0, 0, rot_z))


def figure(name, height=1.80, build=1.0):
    """A jointed figure facing +Y, feet at z=0 of its root. Returns its joints: every joint swings about X
    (positive = the limb swings forward). Proportions are a real adult's: the head is height/7.8."""
    k = height / 1.80
    J = {"root": empty(name)}
    J["pelvis"] = empty(name + ".pelvis", (0, 0, 0.94 * k), J["root"])
    J["spine"] = empty(name + ".spine", (0, 0, 0.04 * k), J["pelvis"])
    shape("sphere", name + ".hips", (0, 0, 0), (0.17 * k * build, 0.12 * k * build, 0.13 * k), J["pelvis"])
    shape("sphere", name + ".torso", (0, 0, 0.27 * k), (0.19 * k * build, 0.13 * k * build, 0.31 * k), J["spine"])
    J["neck"] = empty(name + ".neck", (0, 0, 0.56 * k), J["spine"])
    shape("cyl", name + ".neckm", (0, 0, 0.03 * k), (0.055 * k, 0.055 * k, 0.05 * k), J["neck"])
    shape("sphere", name + ".head", (0, 0.01 * k, 0.175 * k), (0.085 * k, 0.10 * k, 0.115 * k), J["neck"])
    for sd, sx in (("L", -1), ("R", 1)):
        J["sh" + sd] = empty(name + ".sh" + sd, (sx * 0.21 * k * build, 0, 0.50 * k), J["spine"])
        shape("sphere", name + ".uarm" + sd, (0, 0, -0.15 * k),
              (0.052 * k * build, 0.052 * k * build, 0.17 * k), J["sh" + sd])
        J["el" + sd] = empty(name + ".el" + sd, (0, 0, -0.30 * k), J["sh" + sd])
        shape("sphere", name + ".farm" + sd, (0, 0, -0.13 * k),
              (0.042 * k * build, 0.042 * k * build, 0.15 * k), J["el" + sd])
        shape("sphere", name + ".hand" + sd, (0, 0, -0.31 * k), (0.04 * k, 0.03 * k, 0.07 * k), J["el" + sd])
        J["hip" + sd] = empty(name + ".hip" + sd, (sx * 0.095 * k * build, 0, -0.02 * k), J["pelvis"])
        shape("sphere", name + ".thigh" + sd, (0, 0, -0.22 * k),
              (0.082 * k * build, 0.085 * k * build, 0.25 * k), J["hip" + sd])
        J["kn" + sd] = empty(name + ".kn" + sd, (0, 0, -0.45 * k), J["hip" + sd])
        shape("sphere", name + ".shin" + sd, (0, 0, -0.21 * k),
              (0.055 * k * build, 0.06 * k * build, 0.23 * k), J["kn" + sd])
        shape("cube", name + ".foot" + sd, (0, 0.07 * k, -0.44 * k), (0.05 * k, 0.13 * k, 0.045 * k), J["kn" + sd])
    J["_k"] = k
    return J


def key(ob, frame, loc=None, rx=None, rz=None):
    if loc is not None:
        ob.location = loc; ob.keyframe_insert("location", frame=frame)
    if rx is not None or rz is not None:
        e = ob.rotation_euler
        ob.rotation_euler = (e.x if rx is None else rx, e.y, e.z if rz is None else rz)
        ob.keyframe_insert("rotation_euler", frame=frame)


def run_pose(J, frame, phase, effort=1.0, torch=None):
    """One frame of a sprint. phase in radians (one stride = 2 pi; a sprinting adult does about 1.6 strides a second,
    3.2 footfalls). effort 0.6 = a jog, 1 = flat out. torch='R'/'L': that arm is held forward with a torch."""
    k = J["_k"]
    key(J["pelvis"], frame, loc=(0, 0, (0.92 + 0.045 * abs(math.sin(phase))) * k))
    key(J["spine"], frame, rx=-(0.16 + 0.14 * effort))                       # leaning into the run
    key(J["neck"], frame, rx=0.12 + 0.10 * effort)                            # head up, looking where he runs
    for sd, ph in (("L", phase), ("R", phase + math.pi)):
        key(J["hip" + sd], frame, rx=0.22 + (0.55 + 0.35 * effort) * math.sin(ph))
        # heel up as the leg comes through
        key(J["kn" + sd], frame, rx=-(0.18 + (0.9 + 0.5 * effort) * max(0.0, math.cos(ph))))
        if torch == sd:
            key(J["sh" + sd], frame, rx=0.95 + 0.10 * math.sin(2 * ph)); key(J["el" + sd], frame, rx=0.55)
        else:
            key(J["sh" + sd], frame, rx=-(0.55 + 0.35 * effort) * math.sin(ph))
            key(J["el" + sd], frame, rx=1.25 + 0.25 * math.sin(ph))


def walk_pose(J, frame, phase, amp=1.0, torch=None):
    """One frame of a walk. phase in radians, one stride (two steps) = 2 pi; the left leg is furthest forward (heel
    strike) at pi/2. Tie the phase to the distance walked (phase = 2 pi * metres / stride length, a purposeful walk:
    about 1.5 m a stride, 0.9 strides a second) so the planted foot stays put on the floor. amp 1 = full stride,
    0 = standing with both legs under the body (bring it down over the last step to stop)."""
    k = J["_k"]
    key(J["pelvis"], frame, loc=(0, 0, (0.94 - 0.045 * amp * math.sin(phase) ** 2) * k))   # lowest: both feet down
    key(J["spine"], frame, rx=-(0.03 + 0.04 * amp))
    key(J["neck"], frame, rx=0.04)
    for sd, ph in (("L", phase), ("R", phase + math.pi)):
        key(J["hip" + sd], frame, rx=0.40 * amp * math.sin(ph) + 0.03 * amp)
        swing = max(0.0, math.cos(ph))              # the leg coming through: the knee bends to clear the floor
        key(J["kn" + sd], frame, rx=-(0.06 * amp + 1.0 * amp * swing ** 1.6))
        if torch == sd:
            key(J["sh" + sd], frame, rx=0.95 + 0.04 * amp * math.sin(2 * ph)); key(J["el" + sd], frame, rx=0.50)
        else:
            key(J["sh" + sd], frame, rx=-0.30 * amp * math.sin(ph))
            key(J["el" + sd], frame, rx=0.18 + 0.15 * amp * max(0.0, -math.sin(ph)))


def linear():
    """Keys were set on every frame: no easing between them."""
    for a in bpy.data.actions:
        try:
            curves = a.fcurves
        except AttributeError:                       # layered actions (Blender 4.4+)
            curves = [fc for l in a.layers for st in l.strips for cb in st.channelbags for fc in cb.fcurves]
        for fc in curves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _emission(name, color_socket_builder):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    color_socket_builder(nt, em)
    return m


def render(out, clay_frames, near=1.0, far=70.0):
    """depth for every frame, clay for the listed ones."""
    s = bpy.context.scene
    linear()
    vl = s.view_layers[0]

    def depth_nodes(nt, em):                # inverse depth, near = 1 .. far = 0: the scale depth estimators use
        cam = nt.nodes.new("ShaderNodeCameraData")
        inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "DIVIDE"; inv.inputs[0].default_value = 1.0
        nt.links.new(cam.outputs["View Z Depth"], inv.inputs[1])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = True
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 1.0 / far, 1.0 / near
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.0, 1.0
        nt.links.new(inv.outputs[0], mr.inputs["Value"])
        nt.links.new(mr.outputs[0], em.inputs["Color"])
    s.world.use_nodes = True
    bg = s.world.node_tree.nodes.get("Background")
    if bg is None:
        s.world.node_tree.nodes.clear()
        bg = s.world.node_tree.nodes.new("ShaderNodeBackground")
        wo = s.world.node_tree.nodes.new("ShaderNodeOutputWorld")
        s.world.node_tree.links.new(bg.outputs[0], wo.inputs[0])
    bg.inputs[0].default_value = (0, 0, 0, 1)
    s.view_settings.view_transform = "Raw"
    s.cycles.samples, s.cycles.max_bounces, s.cycles.use_denoising = 6, 0, False
    s.render.image_settings.color_mode = "BW"
    vl.material_override = _emission("depth", depth_nodes)
    s.render.filepath = f"{out}/depth/"
    bpy.ops.render.render(animation=True)

    clay = bpy.data.materials.new("clay"); clay.use_nodes = True
    clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.55, 0.55, 1)
    vl.material_override = clay
    sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.0; sun.angle = 0.2
    so = bpy.data.objects.new("sun", sun)
    s.collection.objects.link(so)
    so.rotation_euler = (math.radians(50), 0, math.radians(35))
    bg.inputs[0].default_value = (0.35, 0.38, 0.42, 1)
    s.view_settings.view_transform = "Standard"
    s.cycles.samples, s.cycles.max_bounces = 24, 2
    s.render.image_settings.color_mode = "RGB"
    for f in clay_frames:
        s.frame_set(f)
        s.render.filepath = f"{out}/clay/{f:04d}.png"
        bpy.ops.render.render(write_still=True)


def main():
    """Outside Blender: run a scene file in Blender with this repo on its Python path."""
    from filmkit import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", help="a scene file (e.g. filmkit/previz/example_scene.py)")
    ap.add_argument("out", help="the folder the depth/ and clay/ passes go to")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="passed to the scene: --clay 1,30 --frames 124 ...")
    config.add_args(ap, only={"blender"})
    a = ap.parse_args()
    cfg = config.from_args(a)
    repo = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=repo + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH")
                                               else ""))
    cmd = [cfg.blender, "-b", "--python-use-system-env", "-P", str(Path(a.scene).resolve()), "--",
           str(Path(a.out).resolve()), *a.rest]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.run(cmd, env=env).returncode)


if __name__ == "__main__" and bpy is None:
    main()
