"""Get the board's sung shots ready for the H3 lipsync workflow.

  python -m filmkit.takes.lipprep [<ID>,...]      (default: every sung shot that is not rendered, approved or picked)

dialogue-h3 renders at the start frame's own size. GPT image frames come out at 1672x941, which made a 2.5 s lipsync
spill out of a 24 GB card (22 GB + 3 GB shared, interrupted by gpuwatch). So each sung shot gets a copy of its frame
at a size that fits the card for its length (1248x704, or 1024x576 when the take is long) as its start frame; the
full-size picture stays in its versions. And the rule for every take - room at the beginning and the end - as workflow
params: lead_in (silence before the line, so the face settles before it sings) and tail. The edit (edit/cut.py) starts
a lipsync take at its lead_in.
"""
import argparse
from pathlib import Path

from PIL import Image

from filmkit import boardio, config
from filmkit.takes import h3, lip

HOLD = {"rendered", "approved", "picked"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", default="")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    want = set(boardio.ids(a.ids)) or None

    def prep(b):
        for s in b["shots"]:
            if not boardio.is_sung(s) or s.get("status") in HOLD or (want and s["id"] not in want):
                continue
            src = s.get("start_frame") or ""
            if not src:
                print(s["id"], "no frame")
                continue
            if "_lip" in Path(src).stem:                 # already prepared: go back to the full-size picture
                src = next((v.get("path") or v.get("file") for v in reversed(s.get("versions") or [])
                            if "_lip" not in str(v.get("path") or v.get("file") or "")), src)
            nfr = lip.frames_for(float(s["duration"]) + lip.LEAD + lip.TAIL)
            w, h = lip.size_for(nfr, h3.BUDGET)
            im = Image.open(cfg.at_root(src)).convert("RGB")
            cfg.frames.mkdir(parents=True, exist_ok=True)
            out = cfg.frames / f"{Path(src).stem}_lip{w}.png"
            lip.crop_to(im, w, h).save(out)
            s["start_frame"] = cfg.rel(out)
            wp = dict(s.get("workflow_params") or {})
            wp.update(lead_in=lip.LEAD, tail=lip.TAIL)
            s["workflow_params"] = wp
            print(f"{s['id']}: {w}x{h}, {nfr} frames ({w * h * nfr / 1e6:.0f}M), lead {lip.LEAD} tail {lip.TAIL} "
                  f"<- {Path(src).name}")
    boardio.edit(prep)


if __name__ == "__main__":
    main()
