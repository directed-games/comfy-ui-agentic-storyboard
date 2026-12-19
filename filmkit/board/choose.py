"""A choice of take for a shot, written to the board in one short step.

  python -m filmkit.board.choose <ID>=<part of the take's file name> [<ID>=<part> ...]

Sets the shot's `source_take` (what the edit, the comps and every layered tool read: filmkit.boardio.source_take). The
shot's picture on the board (`pick`) follows, unless the picture is a clip built in the edit (then rebuild that clip
and run board/boardsync.py). Status is not touched: `picked` is the director's word for done, and a picked shot is
left alone. A part that matches no take, or more than one, changes nothing for that shot.
"""
import argparse

from filmkit import boardio, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("choices", nargs="+", metavar="ID=PART")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    want = dict(c.split("=", 1) for c in a.choices)

    def apply(b):
        for s in b["shots"]:
            if s["id"] not in want:
                continue
            if boardio.is_picked(s):
                print(s["id"], "is picked: left alone")
                continue
            hit = [t for t in s.get("takes", []) if want[s["id"]] in t["path"] and not boardio.is_edit(t)]
            if len(hit) != 1:
                print(s["id"], "no single take matches", want[s["id"]], [t["path"][-40:] for t in hit])
                continue
            s["source_take"] = hit[0]["path"]
            edit_pick = any(t["path"] == s.get("pick") and boardio.is_edit(t) for t in s.get("takes", []))
            if not edit_pick:
                s["pick"] = hit[0]["path"]
            print(s["id"], "->", hit[0]["path"][-52:],
                  "(picture on the board is an edit clip: rebuild it)" if edit_pick else "")

    boardio.edit(apply)


if __name__ == "__main__":
    main()
