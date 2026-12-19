"""An example previz scene: two blockings, everything in metres and seconds, to copy for a new shot.

  python -m filmkit.previz.pv filmkit/previz/example_scene.py <out dir> --blocking doorway [--clay 1,13,25,41]
  python -m filmkit.previz.pv filmkit/previz/example_scene.py <out dir> --blocking rush [--speed 5.6]
         [--rate 1.5,1.7] [--effort 1.0] [--clay 1,20,40]

doorway   a door has been knocked in; two people walk through the doorway into the room toward a low lens and stop,
          two more come up behind them to the threshold, and a tall steel cabinet near the lens topples over under
          gravity. The walk is authored, not prompted: real steps at a purposeful 1.35 m/s, the phase of the stride tied
          to the distance walked (so the planted foot stays put on the floor), a stop eased over the last 0.55 s, then
          a slow look round the room. The cabinet pivots on its bottom edge from 30 degrees, already moving, and lands
          with one small bounce (a 1.35 m cabinet is down in about 0.7 s - a take left alone hangs for seconds first).
rush      a courtyard at night: three vans with their back doors open, and a line of people coming out of them and
          sprinting past the lens on both sides. The nearest are already at full speed on the first frame (a take
          that starts from standing waits, then moves at half speed); the others step down from the van floor and
          reach full speed in two strides. --speed (m/s), --rate (strides a second) and --effort (1 = flat out,
          0.6 = a jog) change the pace from the same first frame: everyone starts where they stood. A first blocking
          flat out at 5.6 m/s read as too fast: try 4-4.5 for an urgent run.

Then: previz/pvdepth.py turns depth/ into the control video, a start frame is painted over clay/0001.png, and
previz/pvtake.py renders the take.
"""
import math
import random
import sys

try:
    from filmkit.previz import pv
except ImportError:                      # Blender ran this file directly without the repo on its path
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from filmkit.previz import pv


def doorway(o):
    pv.camera((0.0, 0.0, 0.6), (0.0, 5.0, 1.15), lens=20.0)              # low, looking a little up at the doorway
    # the room: back wall with the doorway (x -1.1 .. 0.9, 2.5 m high) 3.25 m from the lens
    pv.box("floor", (0, 3, -0.05), (14, 16, 0.1))
    pv.box("wallL", (-2.0, 3.25, 1.5), (1.8, 0.1, 3.0))
    pv.box("wallR", (2.0, 3.25, 1.5), (2.2, 0.1, 3.0))
    pv.box("lintel", (-0.1, 3.25, 2.75), (2.0, 0.1, 0.5))
    pv.box("sideL", (-2.9, 1.6, 1.5), (0.1, 3.4, 3.0))
    pv.box("sideR", (3.1, 1.6, 1.5), (0.1, 3.4, 3.0))
    pv.box("ceiling", (0.1, 1.6, 3.0), (6.2, 3.4, 0.1))
    # the corridor they come from
    pv.box("corL", (-1.15, 7.3, 1.3), (0.1, 8.0, 2.6))
    pv.box("corR", (0.95, 7.3, 1.3), (0.1, 8.0, 2.6))
    pv.box("corTop", (-0.1, 7.3, 2.65), (2.2, 8.0, 0.1))
    pv.box("corEnd", (-0.1, 11.3, 1.3), (2.2, 0.1, 2.6))
    # the door, knocked in and leaning at the left; shelves on the left wall; a second cabinet standing at the right
    pv.box("door", (-1.5, 2.45, 1.05), (0.95, 0.06, 2.1), rot_z=math.radians(-30))
    pv.box("shelf", (-2.6, 2.0, 1.0), (0.45, 1.6, 2.0))
    pv.box("cab2", (2.5, 2.95, 0.68), (0.5, 0.65, 1.35))

    # the cabinet going over: it pivots on its bottom right edge and falls to the right under gravity, already moving
    cw, ch = 0.5, 1.35
    piv = pv.empty("cabpiv", (1.05, 1.85, 0))                             # near the lens, right of their path
    pv.box("cab", (-cw / 2, 0, ch / 2), (cw, 0.65, ch), parent=piv)
    th, om, landed = math.radians(30), 1.0, False
    for f in range(1, o["frames"] + 1):
        piv.rotation_euler = (0, th, 0)
        piv.keyframe_insert("rotation_euler", frame=f)
        for _ in range(10):                                               # 1/240 s steps
            if th >= math.pi / 2 and om > 0:
                th, om = math.pi / 2, (-0.22 * om if not landed else 0.0)
                landed = True
            xc = -cw / 2 * math.cos(th) + ch / 2 * math.sin(th)           # its centre of mass beyond the pivot
            om += 3 * 9.81 * xc / (cw ** 2 + ch ** 2) / 240
            th = min(math.pi / 2, th + om / 240)

    def walker(name, x, y0, y1, v=1.35, ph_end=2 * math.pi, stride=1.5, height=1.84, build=1.05, hat=False,
               helmet=False, torch=None, look=0.0):
        """One person walking toward the lens from y0 and stopping at y1: full pace, then a stop over the last
        0.55 s."""
        J = pv.figure(name, height=height, build=build)
        k = J["_k"]
        J["root"].rotation_euler = (0, 0, math.pi)                        # facing the lens
        if hat:                                                           # a brimmed hat: crown and brim
            pv.shape("cyl", name + ".hat", (0, 0.01 * k, 0.33 * k), (0.095 * k, 0.105 * k, 0.055 * k), J["neck"])
            pv.shape("cyl", name + ".brim", (0, 0.01 * k, 0.285 * k), (0.165 * k, 0.175 * k, 0.008 * k), J["neck"])
        if helmet:
            pv.shape("sphere", name + ".helmet", (0, 0.01 * k, 0.19 * k), (0.13 * k, 0.14 * k, 0.13 * k), J["neck"])
        dist_all, t_stop = y0 - y1, 0.55
        t1 = max(0.0, (dist_all - v * t_stop / 2) / v)
        ph0 = ph_end - 2 * math.pi * dist_all / stride
        for f in range(1, o["frames"] + 1):
            t = (f - 1) / pv.FPS
            if t < t1:
                dist, amp = v * t, 1.0
            elif t < t1 + t_stop:
                u = t - t1
                dist, amp = v * t1 + v * (u - u * u / (2 * t_stop)), 1.0 - u / t_stop
            else:
                dist, amp = dist_all, 0.0
            pv.key(J["root"], f, loc=(x, y0 - dist, 0))
            pv.walk_pose(J, f, ph0 + 2 * math.pi * dist / stride, amp, torch)
            settle = min(1.0, max(0.0, (t - t1 - t_stop) / 0.6))           # once stopped, a look round the room
            pv.key(J["neck"], f, rz=look * settle * settle * (3 - 2 * settle))

    walker("lead", -0.38, 3.45, 2.40, hat=True, look=0.35)                # the first into the room
    walker("second", 0.05, 3.85, 2.80, ph_end=math.pi, height=1.86, look=-0.3)   # at the lead's shoulder
    walker("guardL", -0.78, 5.0, 3.75, v=1.2, height=1.82, build=1.12, helmet=True, torch="R", ph_end=1.5 * math.pi)
    walker("guardR", 0.62, 5.3, 3.95, v=1.2, height=1.80, build=1.12, helmet=True, torch="L", ph_end=2.5 * math.pi)
    for n, (x, y) in enumerate(((-0.55, 6.6), (0.40, 7.2))):              # more of them further down the corridor
        J = pv.figure(f"back{n}", height=1.82, build=1.12)
        J["root"].rotation_euler = (0, 0, math.pi)
        pv.shape("sphere", f"back{n}.helmet", (0, 0.01 * J["_k"], 0.19 * J["_k"]), (0.13, 0.14, 0.13), J["neck"])
        for f in range(1, o["frames"] + 1):
            pv.key(J["root"], f, loc=(x, y, 0))
            pv.walk_pose(J, f, 0.0, 0.0, "R")


def rush(o):
    pv.camera((0.0, 0.0, 0.95), (0.25, 10.0, 1.25), lens=22.0)          # low and wide, in their path
    pv.box("ground", (0, 60, -0.05), (300, 300, 0.1))
    pv.box("block", (6, 44, 24), (70, 16, 48))                            # a slab block across the back
    pv.box("block2", (-30, 28, 18), (14, 40, 36), rot_z=0.12)             # a second one down the left side
    pv.shape("cyl", "lamp", (-8.5, 17, 4.5), (0.09, 0.09, 4.5))
    pv.box("lamphead", (-8.1, 17, 9.0), (0.9, 0.3, 0.15))
    for i, (x, y, rz) in enumerate(((-5.4, 13.6, -0.16), (0.9, 15.2, 0.04), (6.6, 13.9, 0.22))):   # back doors to us
        van = pv.empty(f"van{i}", (x, y, 0))
        van.rotation_euler = (0, 0, rz)
        pv.box(f"van{i}.body", (0, 0.35, 1.30), (2.0, 4.6, 1.9), parent=van)
        pv.box(f"van{i}.cab", (0, 3.2, 0.95), (1.95, 1.3, 1.2), parent=van)
        pv.box(f"van{i}.roofedge", (0, -1.93, 2.21), (2.0, 0.06, 0.08), parent=van)
        for sx in (-1, 1):
            pv.shape("cyl", f"van{i}.wh{sx}a", (sx * 0.95, -1.2, 0.36), (0.36, 0.36, 0.12), van, (0, math.pi / 2, 0))
            pv.shape("cyl", f"van{i}.wh{sx}b", (sx * 0.95, 2.7, 0.36), (0.36, 0.36, 0.12), van, (0, math.pi / 2, 0))
            hinge = pv.empty(f"van{i}.hinge{sx}", (sx * 1.0, -1.95, 1.30), van)
            hinge.rotation_euler = (0, 0, sx * math.radians(-105))
            pv.box(f"van{i}.door{sx}", (-sx * 0.5, 0, 0), (1.0, 0.05, 1.85), parent=hinge)

    random.seed(4)
    speed = pv.opt("--speed", 5.6)                                        # m/s
    rate = tuple(float(v) for v in pv.opt("--rate", "1.5,1.7", str).split(","))   # strides a second
    effort = pv.opt("--effort", 1.0)                                      # 1 = flat out, 0.6 = a jog
    # who is where at the first frame (x, distance from the lens), when they start, which hand holds a torch:
    # the nearest are already at full speed
    line = [(-0.85, 2.3, 0.0, "L"), (0.75, 4.6, 0.0, "R"), (-1.9, 7.2, 0.0, None), (2.2, 8.6, 0.0, "R"),
            (-0.4, 10.4, 0.0, "L"), (-4.9, 11.3, 0.10, None), (1.0, 12.9, 0.25, "R"), (5.9, 11.5, 0.40, "L"),
            (-5.3, 12.2, 0.75, "R"), (0.6, 13.8, 0.95, None), (6.3, 12.4, 1.15, "R"), (-5.1, 12.2, 1.50, "L"),
            (1.1, 13.8, 1.75, "R"), (6.1, 12.4, 2.00, None), (-5.3, 12.2, 2.40, None), (0.7, 13.8, 2.65, "L"),
            (6.2, 12.4, 2.90, "R")]
    for n, (x0, y0, t0, torch) in enumerate(line):
        J = pv.figure(f"runner{n}", height=random.uniform(1.76, 1.90), build=1.12)   # gear: broader than bare
        J["root"].rotation_euler = (0, 0, math.pi)                                    # facing the lens
        ph0, r = random.uniform(0, 6.28), random.uniform(*rate)
        xt = x0 * 0.55 + (0.75 if x0 >= 0 else -0.75)                                 # passes either side of the lens
        for f in range(1, o["frames"] + 1):
            t = (f - 1) / pv.FPS
            run = max(0.0, t - t0)
            ramp = min(1.0, run / 0.35)                                               # two strides to full speed
            dist = speed * (run - 0.175 * ramp * ramp if run >= 0.35 else run * run / 0.7)
            y = y0 - dist
            u = min(1.0, dist / max(0.1, y0 - 1.0))
            hop = 0.5 * max(0.0, 1 - run / 0.22) if t0 > 0 else 0.0                   # the step down from the van
            pv.key(J["root"], f, loc=(x0 + (xt - x0) * u, y, hop))
            pv.run_pose(J, f, ph0 + 2 * math.pi * r * run,
                        effort=min(0.55, effort) + (effort - min(0.55, effort)) * ramp, torch=torch)


def build():
    o = pv.args()
    blocking = pv.opt("--blocking", "doorway", str)
    pv.reset(o["frames"], o["size"])
    {"doorway": doorway, "rush": rush}[blocking](o)
    pv.render(o["out"], o["clay"])


if pv.bpy is not None:                   # inside Blender
    build()
elif __name__ == "__main__":
    sys.exit("run this inside Blender: python -m filmkit.previz.pv filmkit/previz/example_scene.py <out dir> ...")
