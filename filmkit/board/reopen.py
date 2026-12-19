"""A shot the director's own note reopened: its status goes back to `rendered` and, if given, a new take is listed on
it and becomes the take the film is cut from (`source_take`). The pick, trims, speed, audio and annotations stay as they
are; board/boardsync.py then shows the film's new version on the card and edit/sidebyside.py --reopened puts the
comparison beside it.

  python -m filmkit.board.reopen <ID> [--take <file>] [--label "<plain words>"] [--workflow W] [--seed N]
                                      [--params '{"lead_in": 0.6}'] [--why "<the note, in the director's words>"]

Only for a shot whose open request (or a note in chat) is the director's own: a `picked` shot is otherwise never
touched. --take is a file under the root (absolute or relative to it). Writes through the board app's own save (atomic,
with a copy in history/), so the page picks it up.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from filmkit import boardio, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot")
    ap.add_argument("--take", help="a take to list on the shot and cut the film from")
    ap.add_argument("--label", default="", help="the take's label, in plain words")
    ap.add_argument("--workflow", default="", help="the workflow the take came from")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--params", default="{}", help="JSON merged into the take's params (e.g. its lead_in)")
    ap.add_argument("--why", default="", help="the note that reopened the shot, kept on the take")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    path = None
    if a.take:
        f = Path(a.take)
        f = f if f.is_absolute() else cfg.root / f
        if not f.is_file():
            sys.exit(f"no file {f}")
        path = cfg.rel(f)
    params = json.loads(a.params)

    def apply(b):
        s = next((x for x in b["shots"] if x["id"] == a.shot), None)
        if s is None:
            sys.exit(f"no shot {a.shot}")
        was = s.get("status")
        s["status"] = "rendered"
        if path:
            takes = s.setdefault("takes", [])
            t = next((t for t in takes if t.get("path") == path), None)
            if t is None:
                t = {"path": path, "label": a.label, "created": time.strftime("%Y-%m-%d %H:%M")}
                if a.workflow:
                    t["workflow"] = a.workflow
                if a.seed is not None:
                    t["seed"] = a.seed
                takes.append(t)
            t["params"] = {**t.get("params", {}), **params}
            if a.why:
                t["why"] = a.why
            s["source_take"] = path
        return was

    was = boardio.edit(apply)
    print(f"{a.shot}: {was} -> rendered" + (f"; source_take {path.split('/')[-1]}" if path else ""))


if __name__ == "__main__":
    main()
