"""Put shoot/<ID>.png frames (made outside the board: frames/shoot.py, frames/codex_image.py, a plate) on the board as
the shot's newest start-frame version.

  python -m filmkit.board.attach <ID>[,<ID>...] [--tag b] [--note "..."] [--reshoot] [--model "gpt-image (codex)"]

Copies shoot/<ID>[_<tag>].png into the board's frames/<ID>_<date>[_<tag>].png and adds it as a version (the app's
own revise.add_versions: the frame that was there stays a version and can be picked again). Never touches a shot
that is approved, rendered or picked (the director's, or done), and never marks anything approved. --reshoot is for
a RENDERED shot whose picture the director asked to change: its frame is replaced and it goes back to 'frames' so
it is taken again.
"""
import argparse
import datetime as dt
import json
import shutil

from filmkit import boardio, config

HOLD = {"approved", "rendered", "picked"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--tag", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--model", default="gpt-image (codex)", help="what made the picture, as the version records it")
    ap.add_argument("--reshoot", action="store_true",
                    help="the director asked for this shot's picture to change: replace the frame of a RENDERED shot "
                         "(never an approved or picked one) and set it back to 'frames' so it is taken again")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from storyboard import revise as rv
    day = dt.date.today().strftime("%Y%m%d")

    def apply(b):
        shots = {s["id"]: s for s in b["shots"]}
        for sid in boardio.ids(a.ids):
            src = cfg.shoot / (f"{sid}_{a.tag}.png" if a.tag else f"{sid}.png")
            sh = shots.get(sid)
            if sh is None or not src.is_file():
                print(sid, "skipped: no shot or no", src.name)
                continue
            if sh.get("status") in HOLD and not (a.reshoot and sh["status"] == "rendered"):
                print(sid, "skipped: status", sh["status"])
                continue
            if a.reshoot:
                sh["status"] = "frames"
                sh["notes"] = ((sh.get("notes") or "") + " | " + a.note).strip(" |")
            cfg.frames.mkdir(parents=True, exist_ok=True)
            dst = cfg.frames / f"{sid}_{day}{'_' + a.tag if a.tag else ''}.png"
            shutil.copyfile(src, dst)
            meta = src.with_suffix(".json")
            refs = json.loads(meta.read_text(encoding="utf-8")).get("refs", []) if meta.is_file() else []
            rv.add_versions(sh, [{"path": cfg.rel(dst), "model": a.model, "seed": 0, "from": "attach",
                                  "note": a.note or f"made from {len(refs)} reference picture(s)"}])
            print(sid, "->", dst.name, sh["status"])

    boardio.edit(apply)


if __name__ == "__main__":
    main()
