"""Put a take that was rendered outside the board's own render (takes/extras.py, a plate, a second angle) on a shot of
the board, as the take the edit builds from - in one short step, from a fresh read of the board.

  python -m filmkit.board.addtake <ID> <take.mp4> "<label in plain words>" [--frame <new start frame.png>
                                  --note "<why the frame changed>"] [--seed 7] [--motion "<the take's wording>"]
                                  [--workflow NAME]

The take becomes the shot's `source_take` (filmkit.boardio.source_take), and its `pick` unless the board shows a clip
built in the edit there. With --frame the shot's start frame changes too, and the new frame is added to its
`versions` (the old one stays in that list). Status: a shot that had no take becomes `rendered`. A picked shot is the
director's: never touched. Label takes in plain words ("the walk, slower"), not take numbers: the director picks
by eye.
"""
import argparse
import time
from pathlib import Path

from filmkit import boardio, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sid")
    ap.add_argument("take")
    ap.add_argument("label")
    ap.add_argument("--frame")
    ap.add_argument("--note", default="")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--motion")
    ap.add_argument("--workflow", help="the take's workflow name (default: the movement graph's name)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    take = Path(a.take).resolve()
    if not take.is_file():
        raise SystemExit(f"no such take: {take}")
    path = cfg.rel(take)
    frame = None
    if a.frame:
        frame = cfg.rel(a.frame)
        if not (cfg.root / frame).is_file():
            raise SystemExit(f"no such frame: {frame}")

    def apply(b):
        s = next((x for x in b["shots"] if x["id"] == a.sid), None)
        if s is None:
            raise SystemExit(f"{a.sid}: no such shot on the board")
        if boardio.is_picked(s):
            raise SystemExit(f"{a.sid} is picked on the board: it is the director's, left alone")
        s.setdefault("takes", [])
        if not any(t["path"] == path for t in s["takes"]):
            s["takes"].append({"path": path, "label": a.label,
                               "workflow": a.workflow or config.graph_name("movement"), "seed": a.seed,
                               "stage": "final", "created": time.strftime("%Y-%m-%d %H:%M")})
        s["source_take"] = path
        if "/takes/edit/" not in (s.get("pick") or ""):
            s["pick"] = path
        if frame:
            s["start_frame"] = frame
            vs = s.setdefault("versions", [])
            if not any(v.get("path") == frame for v in vs):
                vs.append({"path": frame, "model": "gpt-image (codex)", "seed": 0, "from": "addtake",
                           "note": a.note or a.label})
        if a.motion:
            s["motion_prompt"] = a.motion
        if s.get("status") in ("draft", "frames", "approved"):
            s["status"] = "rendered"
        print(a.sid, "->", path, "| frame:", s.get("start_frame", "")[-44:], "| status", s["status"])

    boardio.edit(apply)


if __name__ == "__main__":
    main()
