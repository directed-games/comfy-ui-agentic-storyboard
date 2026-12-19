"""A face shot cut from a plain movement take, given a background that moves.

A movement take of a face animates the face and freezes everything behind it, exactly as a lipsync take does: a run
of face shots in front of a crowd reads as people in front of photographs. The face frames stay the approved ones;
only what is behind them changes.

  python -m filmkit.layers.facebg prep ID [ID ...]
        after an edit run (edit/cut.py): saves the shot's trim (cut/shots/<ID>.mp4) as cut/layers/<ID>_face.mp4 and
        queues its cut-out (layers/matte.py --queue). Needs ComfyUI.
  python -m filmkit.layers.facebg comp ID <BG take> [--bg-start S] [--install]
        (no --bg-start: the liveliest stretch of the take) measures the background take first (measure/stillscan.py:
        a still one is refused), composites to cut/layers/<ID>_facebg.mp4; --install copies it to cut/post/<ID>.mp4
        with a recipe beside it (delete both to go back to the take). The clip as it was is kept in the work folder's
        _keep/<ID>/.

Look at the before/after before --install.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from filmkit import config


def prep(cfg, ids):
    for sid in ids:
        src = cfg.cut / "shots" / f"{sid}.mp4"
        face = cfg.cut / "layers" / f"{sid}_face.mp4"
        face.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, face)
        r = config.run_tool("layers.matte", [face, face.with_name(f"{sid}_face_matte.mp4"), "--queue"])
        if r.returncode:
            sys.exit(f"{sid}: the cut-out failed")


def comp(cfg, sid, bg, bg_start=None, install=False):
    import cv2
    from filmkit.measure import stillscan
    face = cfg.cut / "layers" / f"{sid}_face.mp4"
    matte = face.with_name(f"{sid}_face_matte.mp4")
    out = cfg.cut / "layers" / f"{sid}_facebg.mp4"
    n = int(cv2.VideoCapture(str(face)).get(cv2.CAP_PROP_FRAME_COUNT))
    total = int(cv2.VideoCapture(str(bg)).get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cfg.fps
    if bg_start is not None:
        start = bg_start
    else:                       # the liveliest stretch of the take: a crowd can take a second or two to wake up
        cands = [k * 0.25 for k in range(2, int(((total - n) / fps) / 0.25) + 1)] or [0.0]
        start = max(cands, key=lambda s: stillscan.alive(bg, s, s + n / fps, cover=matte)[4:1:-2])
    _, _, med, quiet, moving = stillscan.alive(bg, start, start + n / fps, cover=matte)
    print(f"{bg.name}: over the {n} frames used, of what shows round the face: median change {med:.2f}, "
          f"quiet {quiet:.2f}, moving {moving:.2f}")
    if stillscan.verdict(med, quiet, moving).startswith("STILL"):
        sys.exit("that background is still over the stretch used: make it again, or read it from another --bg-start")
    r = config.run_tool("layers.comp", [face, matte, bg, out, "--bg-start", start])
    if r.returncode:
        sys.exit(f"{sid}: the composite failed")
    if install:
        post = cfg.post / f"{sid}.mp4"
        post.parent.mkdir(parents=True, exist_ok=True)
        if post.is_file():
            keep = cfg.keep / sid
            keep.mkdir(parents=True, exist_ok=True)
            shutil.copy2(post, keep / f"{sid}_before_facebg_{time.strftime('%Y%m%d_%H%M')}.mp4")
        shutil.copy2(out, post)
        post.with_suffix(".recipe.json").write_text(json.dumps({
            "how": "layers/facebg.py: the shot's own trim, cut out, over a background take",
            "face": face.name, "background": bg.name, "bg_start": start, "frames": n,
            "back": "delete this file and the .mp4 beside it: the edit then cuts the shot from its take again"},
            indent=1), encoding="utf-8")
        print(f"installed: {post}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "comp"])
    ap.add_argument("args", nargs="+", help="prep: shot ids; comp: shot id and the background take")
    ap.add_argument("--bg-start", type=float, default=None)
    ap.add_argument("--install", action="store_true")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    if a.cmd == "prep":
        prep(cfg, a.args)
        return
    if len(a.args) != 2:
        sys.exit("comp takes a shot id and a background take")
    comp(cfg, a.args[0], Path(a.args[1]), a.bg_start, a.install)


if __name__ == "__main__":
    main()
