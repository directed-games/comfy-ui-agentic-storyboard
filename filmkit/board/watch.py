"""Watch the board for the director: one line for each request sent from a card, each request typed on a card, each
shot approved (status -> `picked`) and each pick changed. The board page saves storyboard.json; this polls the file.

  python -m filmkit.board.watch [--every 3]

The director approves on the board without a word in chat: run this beside a session (or re-read the board) so an
approval is seen before a shot is touched. Reads only; stop it with Ctrl+C.
"""
import argparse
import json
import time

from filmkit import config


def snap(path):
    try:
        b = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {s["id"]: (s.get("status"), s.get("request") or "", s.get("request_sent_at"),
                      (s.get("pick") or "").split("/")[-1]) for s in b.get("shots", [])}


def changes(prev, cur):
    """The lines worth printing between two snapshots."""
    out = []
    for sid, (st, rq, sent, pk) in cur.items():
        ost, orq, osent, opk = prev.get(sid, (None, "", None, ""))
        if sent and sent != osent:
            out.append(f"REQUEST SENT {sid} {sent}: {rq[:400]}")
        elif rq != orq and rq:
            out.append(f"REQUEST TYPED {sid}: {rq[:300]}")
        if st != ost and st == "picked":
            out.append(f"APPROVED {sid} pick {pk}")
        elif st == "picked" and pk != opk:
            out.append(f"PICK CHANGED {sid} {opk} -> {pk}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=3.0, help="seconds between looks at the file")
    config.add_args(ap, only={"root", "boards", "board"})
    a = ap.parse_args()
    f = config.from_args(a).board_file
    prev, mt = snap(f), (f.stat().st_mtime if f.is_file() else 0)
    print("watching", f, flush=True)
    while True:
        time.sleep(a.every)
        try:
            m = f.stat().st_mtime
        except OSError:
            continue
        if m == mt:
            continue
        mt = m
        cur = snap(f)
        if cur is None or prev is None:
            prev = cur or prev
            continue
        for line in changes(prev, cur):
            print(line, flush=True)
        prev = cur


if __name__ == "__main__":
    main()
