"""The rough cut, built from the board: each shot's chosen take, cut from inside the take at the shot's length (and
played faster where the take says retime), laid against the song by the board's own cut points.

  python -m filmkit.edit.cut [--draft] [--from 60] [--to 90] [--stills]

Per shot, in order: a made shot in cut/post/<ID>.mp4 (titles, composites, layered lipsync), cut to length already;
else the shot's source take (boardio.source_take: its `source_take`, else its pick, else its newest take); no take ->
its start frame held (so the cut is always the whole song); no frame -> black.

Where a take is cut:
  - a lipsync take (shot kind "LS") from its lead-in (the take's params.lead_in: its voice starts there), less the
    frames the lipsync models draw the mouth early (measure/lipshift.py's plan for the shot);
  - a movement take from the window of the shot's length with the best motion, preferring one that is already moving
    on its first frames (motion_start): a generated take wakes slowly, and a pause at the head of a shot reads as one;
  - or as film.json "cut.shots.<ID>" says: {"start": s, "speed": x, "window": "l,t,z", "peak_at": t, "hold": false}.
    That table is where a cut chosen by eye goes (the window where the light is steady and the eyes are on the lens,
    the frame where a hit lands on the beat). A calm movement is left at its own pace: speed 1.0.
Lipsync shots are held at their start frame's exposure (hold_light) unless "hold" is false.

After the trims:
  - each run of consecutive shots with `facelock: true` on the board is locked as one group (layers/facelock.py in
    ComfyUI's Python: every face lands on the same mark at the same size, so the cuts read as one face becoming the
    next);
  - shots listed in the work folder's rain_shots.json get the rain layer (layers/rain.py) after the trim and the face
    lock, at their scene's angle and weight. Shots made in cut/post/ got theirs when they were composited.
    A face that fills the frame needs a matte ("front": true): with every sheet drawn across it, the rain is brightest
    exactly on the lit face and reads as scratch lines on the film. With the person cut out (layers/matte.py) the far
    sheets fall behind them and only a trace of the near one in front: a wet face in rain, as a long lens sees it.
    The cut-out is kept in cut/layers/<ID>_rainfront.mp4 and made again only when the trimmed clip changes.

Writes cut/edit.json, the trimmed shots in cut/shots/, and cut/<board>_cut[_draft].mp4 (edit/assemble.py).
The board is read, never changed. Effects (edit/fx.py) come after the picture is right: this is the picture and the
song.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from filmkit import boardio, config


def motion_start(src, need, fps=24):
    """Where to cut into a movement take: the window of `need` seconds with the best motion, preferring one that is
    already moving on its first frames (no pause at the start of a shot; generated takes wake slowly). Measured with
    optical flow on a small copy; cached in cut/motionpick.json. Calm takes (no clear best) start 1.2 s in."""
    import cv2
    import numpy as np
    picks = config.get().cut / "motionpick.json"
    cache = json.loads(picks.read_text()) if picks.is_file() else {}
    key = f"{Path(src).name}|{need:.3f}"
    if key in cache:
        return cache[key]
    cap, prev, m = cv2.VideoCapture(str(src)), None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (256, 144)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            m.append(float(np.sqrt((fl ** 2).sum(-1)).mean()))
        else:
            m.append(0.0)
        prev = g
    cap.release()
    m = np.array(m)
    n, w = len(m), int(round(need * fps))
    lo, hi = int(0.6 * fps), n - w
    if hi <= lo:
        start = max(0.0, (n - w) / fps / 2)
    else:
        sc = np.array([m[i:i + w].mean() + 0.6 * m[i:i + 6].mean() for i in range(lo, hi + 1)])
        best = int(sc.argmax())
        start = (lo + best) / fps if sc.max() > 1.15 * np.median(sc) else min(1.2, hi / fps)
    cache[key] = round(float(start), 3)
    picks.parent.mkdir(parents=True, exist_ok=True)
    picks.write_text(json.dumps(cache, indent=1))
    return cache[key]


def hold_light(take, clip, fps=24):
    """Hold a lipsync shot at its start frame's exposure. H3 lifts dark frames over the first second or two (measured:
    a mean brightness of 25 rising to 44, another 16 to 60) though the prompt asks it to keep the frame's light: on
    screen that reads as a camera's auto-exposure catching up. The take's first frame is the start frame, so its
    brightness is the target; the clip's brightness is smoothed over 9 frames first, so a mouth opening wide in a
    close-up cannot make the light pulse (under 2 levels a frame). Clips that stay within 8% are left alone.
    Rewrites `clip` in place; returns a note."""
    import subprocess

    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(take))
    ok, f0 = cap.read()
    cap.release()
    if not ok:
        return ""
    ref = float(cv2.cvtColor(cv2.resize(f0, (320, 180)), cv2.COLOR_BGR2GRAY).mean())
    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()                                   # Windows will not replace a file that is still open
    if not frames or ref < 1:
        return ""
    lum = np.array([cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).mean() for f in frames])
    k = 9                                           # ~0.4 s: tight enough for a fast lift, loose enough for a mouth
    sm = np.convolve(np.pad(lum, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    gain = np.clip(ref / np.maximum(sm, 1), 0.55, 1.5)
    if np.abs(gain - 1).max() < 0.08:
        return ""
    h, w = frames[0].shape[:2]
    tmp = Path(str(clip) + ".hold.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
                          str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(tmp)],
                         stdin=subprocess.PIPE)
    for f, g in zip(frames, gain):
        p.stdin.write(np.clip(f.astype(np.float32) * g, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    tmp.replace(clip)
    return f"  light held x{gain.min():.2f}-{gain.max():.2f}"


def take_of(s):
    """The take a shot is cut from: never an 'edit' take (board/boardsync.py's copy of the film's version)."""
    return boardio.source_take(s)


def settings():
    """film.json "cut": {"size": [w, h], "grain": 2.6, "shots": {ID: {start, speed, window, peak_at, hold}}}."""
    c = config.film("cut")
    return {"size": c.get("size", [1280, 720]), "grain": c.get("grain", 2.6), "shots": c.get("shots", {})}


def lock_faces(cfg, board_shots, shots, report):
    """Each run of consecutive face-lock shots is locked as one group, so every face lands on the same mark."""
    runs, run = [], []
    for s, sh in zip(board_shots, shots):
        if s.get("facelock") and str(sh.get("clip", "")).startswith("shots/"):
            run.append(cfg.cut / sh["clip"])
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    for run in runs:
        r = config.run_tool("layers.facelock", [str(c) for c in run], python=cfg.comfy_python,
                            capture_output=True, text=True)
        report.extend(line for line in r.stdout.splitlines() if line.startswith("facelock"))
        if r.returncode:
            print("FACELOCK FAILED", r.stderr[-300:])


def add_rain(cfg, board_shots, shots, report):
    """Rain as its own layer, on the trimmed shots listed in rain_shots.json (work folder)."""
    f = cfg.work / "rain_shots.json"
    wet = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    for s, sh in zip(board_shots, shots):
        r = wet.get(s["id"])
        if not isinstance(r, dict) or r.get("by_hand") or not str(sh.get("clip", "")).startswith("shots/"):
            continue
        clip = cfg.cut / sh["clip"]
        tmp = clip.with_name(clip.stem + "_wet.mp4")
        args = [str(clip), str(tmp), "--angle", str(r.get("angle", 5)), "--heavy", str(r.get("heavy", 1.0)),
                "--gain", str(r.get("gain", 1.0)), "--soft", str(r.get("soft", 1.0))]
        how = ""
        if r.get("where"):                                 # indoors: only under the hole in the roof
            args += ["--where", r["where"]]
            how = ", only where the roof is open"
        if r.get("front"):
            mat = cfg.cut / "layers" / f"{s['id']}_rainfront.mp4"
            sig = mat.with_suffix(".md5")
            md5 = hashlib.md5(clip.read_bytes()).hexdigest()
            if not (mat.is_file() and sig.is_file() and sig.read_text() == md5):
                mat.parent.mkdir(parents=True, exist_ok=True)
                m = config.run_tool("layers.matte", [str(clip), str(mat)], capture_output=True, text=True)
                if m.returncode == 0 and mat.is_file():
                    sig.write_text(md5)
                elif mat.is_file():
                    print(s["id"], "RAIN: no new cut-out (ComfyUI busy?), using the one from the last build")
                else:
                    print(s["id"], "RAIN: NO CUT-OUT, rain falls across the face:", (m.stderr or m.stdout)[-200:])
            if mat.is_file():
                args += ["--front", str(mat)]
                how = ", behind the person"
        q = config.run_tool("layers.rain", args, capture_output=True, text=True)
        if q.returncode or not tmp.is_file():
            print(s["id"], "RAIN FAILED", q.stderr[-300:])
            continue
        tmp.replace(clip)
        report.append(f"{s['id']:5} rain layer (angle {r.get('angle', 5)}, heavy {r.get('heavy', 1.0)}, "
                      f"gain {r.get('gain', 1.0)}{how})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true", help="half size and fast")
    ap.add_argument("--stills", action="store_true",
                    help="every shot as its start frame held (an edit test: judge the cut and effects, not takes)")
    ap.add_argument("--from", dest="t_from", type=float, default=0.0)
    ap.add_argument("--to", dest="t_to", type=float, default=1e9)
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    st = settings()
    b = boardio.read()
    (cfg.cut / "shots").mkdir(parents=True, exist_ok=True)
    shots, report = [], []
    for s in b["shots"]:
        if s["song_out"] <= a.t_from or s["song_in"] >= a.t_to:
            shots.append({"black": True, "to": s["song_out"]})
            continue
        post = cfg.post / f"{s['id']}.mp4"                # a made shot (post.py, composites, layered lipsync) wins
        if post.is_file() and (not a.stills or s.get("kind") == boardio.MADE_IN_EDIT):
            shots.append({"clip": f"post/{s['id']}.mp4", "to": s["song_out"]})
            report.append(f"{s['id']:5} post")
            continue
        t = None if a.stills else take_of(s)
        if t:
            src = cfg.at_root(t["path"])
            p = t.get("params") or {}
            o = st["shots"].get(s["id"], {})
            speed = o.get("speed", p.get("retime", 1.0))
            if "start" in o:
                start = o["start"]
            elif boardio.is_sung(s):                     # a lipsync take: the line starts after its lead-in,
                from filmkit.measure import lipshift     # less the frames the models draw the mouth early
                start = max(0.0, float(p.get("lead_in", 0) or 0) - lipshift.shifts().get(s["id"], 0) / cfg.fps)
            else:
                start = motion_start(src, float(s["duration"]) * float(speed), cfg.fps)
            dst = cfg.cut / "shots" / f"{s['id']}.mp4"
            args = [str(src), str(dst), "--seconds", f"{s['duration']:.3f}", "--speed", str(speed),
                    "--size", "x".join(str(v) for v in st["size"]), "--fps", str(cfg.fps)]
            args += ["--peak-at", str(o["peak_at"])] if "peak_at" in o else ["--start", str(start)]
            if o.get("window"):
                args += ["--window", o["window"]]
            r = config.run_tool("timing.trim", args, capture_output=True, text=True)
            if r.returncode:
                print(s["id"], "TRIM FAILED", r.stderr[-300:])
                shots.append({"black": True, "to": s["song_out"]})
                continue
            held = hold_light(src, dst, cfg.fps) if boardio.is_sung(s) and o.get("hold", True) else ""
            shots.append({"clip": f"shots/{s['id']}.mp4", "to": s["song_out"]})
            report.append(f"{s['id']:5} take  {Path(t['path']).name}  x{speed}  from {start}s{held}")
        elif s.get("start_frame") and s.get("kind") != boardio.MADE_IN_EDIT:
            shots.append({"still": str(cfg.at_root(s["start_frame"])), "to": s["song_out"]})
            report.append(f"{s['id']:5} still")
        else:
            shots.append({"black": True, "to": s["song_out"]})
            report.append(f"{s['id']:5} black ({s.get('kind', '')})")
    lock_faces(cfg, b["shots"], shots, report)
    add_rain(cfg, b["shots"], shots, report)
    edit = {"fps": cfg.fps, "size": st["size"], "audio": str(cfg.song), "grain": st["grain"], "shots": shots}
    (cfg.cut / "edit.json").write_text(json.dumps(edit, indent=1), encoding="utf-8")
    print("\n".join(report))
    name = f"{cfg.board}_cut" + ("_draft" if a.draft else "") + ".mp4"
    args = [str(cfg.cut / "edit.json"), str(cfg.cut / name)]
    if a.draft:
        args.append("--draft")
    if a.t_from or a.t_to < 1e9:
        args += ["--from", str(a.t_from), "--to", str(min(a.t_to, 1e6))]
    r = config.run_tool("edit.assemble", args)
    if r.returncode:
        sys.exit("assemble failed")


if __name__ == "__main__":
    main()
