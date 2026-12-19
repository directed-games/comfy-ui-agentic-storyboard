"""For every lipsync shot: the newest H3 lipsync take beside the newest LTX 2.5 lipsync take, cut as the film cuts
them, over the song (edit/compare.py) -> <out>/review/lipsync/<ID>.mp4. Shots missing either take are listed and
skipped. Use it to choose one model per shot by eye and ear, after the measures (measure/syncnet.py) have narrowed it.

  python -m filmkit.edit.lipgrid [ID,ID,...] [--since "YYYY-MM-DD HH:MM"]

--since: only takes made at or after this time (the `created` stamp on the board), for example only the takes
rendered after a change of prompt (takes driven by the voice alone, after the words left the prompts).
The two workflows are config.graph_name("lipsync") and config.graph_name("ltx_lipsync").
"""
import argparse

from filmkit import boardio, config
from filmkit.edit.compare import compare


def newest(s, wf, since):
    ts = [t for t in s.get("takes") or [] if t.get("workflow") == wf and t.get("created", "") >= since]
    return ts[-1]["path"] if ts else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", default="")
    ap.add_argument("--since", default="", help='"YYYY-MM-DD HH:MM": only takes made since then')
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    want = set(boardio.ids(a.ids))
    out = cfg.out / "review" / "lipsync"
    out.mkdir(parents=True, exist_ok=True)
    wf_h3, wf_ltx = config.graph_name("lipsync"), config.graph_name("ltx_lipsync")
    for s in boardio.shots():
        if not boardio.is_sung(s) or (want and s["id"] not in want):
            continue
        h3, ltx = newest(s, wf_h3, a.since), newest(s, wf_ltx, a.since)
        if not (h3 and ltx):
            print(s["id"], "missing", "H3" if not h3 else "", "LTX" if not ltx else "")
            continue
        try:
            compare(s["id"], out / f"{s['id']}.mp4", [f"H3={cfg.at_root(h3)}", f"LTX 2.5={cfg.at_root(ltx)}"])
            print(s["id"], "ok")
        except Exception as e:                       # one shot's failure must not end the grid
            print(s["id"], "FAILED", str(e)[-200:])


if __name__ == "__main__":
    main()
