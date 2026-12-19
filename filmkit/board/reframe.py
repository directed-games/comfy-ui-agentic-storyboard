"""Give a shot a new frame after its take was made from the old one: copy shoot/<src>.png to the board's
frames/<ID>_<date>_<tag>.png, add it as a version and as the start frame, and put the shot back to 'frames' so it is
rendered again. Refuses approved and picked shots (the director's).

  python -m filmkit.board.reframe <ID> <tag> [--src <shoot picture name>] [--note "..."]

The shot's older takes stay on it: the new frame starts a new round, it does not erase the last one.
"""
import argparse
import datetime as dt
import shutil
import sys

from filmkit import boardio, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sid")
    ap.add_argument("tag")
    ap.add_argument("--src", help="the picture's name in shoot/ without .png (default: the shot id)")
    ap.add_argument("--note", default="")
    ap.add_argument("--model", default="gpt-image (codex)", help="what made the picture, as the version records it")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    src = cfg.shoot / f"{a.src or a.sid}.png"
    if not src.is_file():
        sys.exit(f"no picture {src}")

    def apply(b):
        s = next((x for x in b["shots"] if x["id"] == a.sid), None)
        if s is None:
            sys.exit(f"{a.sid}: no such shot on the board")
        if s.get("status") in ("approved", "picked"):
            sys.exit(f"{a.sid} is {s['status']}: the director's, not changed")
        cfg.frames.mkdir(parents=True, exist_ok=True)
        dst = cfg.frames / f"{a.sid}_{dt.date.today():%Y%m%d}_{a.tag}.png"
        shutil.copyfile(src, dst)
        rel = cfg.rel(dst)
        s.setdefault("versions", []).append({"path": rel, "model": a.model, "seed": 0, "from": "reframe",
                                             "note": a.note})
        s["start_frame"] = rel
        old = s.get("status")
        s["status"] = "frames"
        print(f"{a.sid}: {old} -> frames, start frame {dst.name} ({len(s.get('takes') or [])} older takes kept)")

    boardio.edit(apply)


if __name__ == "__main__":
    main()
