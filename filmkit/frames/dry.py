"""Start frames made dry of falling rain (rain is its own layer: layers/rain.py), three image edits at a time.

Rain painted into a start frame does not survive a video model (it stops, crawls over faces, or grows into a column of
water). So the frame is made dry and the rain goes on as its own layer over the finished take.

  python -m filmkit.frames.dry <ID>[,<ID>...]      -> <out>/shoot/dry/<ID>.png   (look at them, then --attach)
  python -m filmkit.frames.dry --attach <ID,...>   -> the dry picture becomes the shot's frame (shoot/<ID>_dry.png,
                                                     board/attach.py with tag "dry"); shoot/<ID>.png stays the picture
                                                     with rain. Only a shot whose status is "frames": never a rendered,
                                                     approved or picked one.

The edit (GPT image through frames/codex_image.py) removes streaks and drops in the air and strings of water hanging
off people; damp skin, wet hair, wet ground and every light stay. An edit asked to remove rain also takes beams, shafts
of light, haze and small lights for rain: film.json's "dry" section names, per shot, the light to keep:
  {"dry": {"SHOT01": "The pale shaft of light from the roof stays, with its haze."}}
The prompt goes to an outside service: it describes the picture only.
"""
import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from filmkit import boardio, config
from filmkit.layers.common import gpt_image

EDIT = ("Edit this photograph: remove all the falling rain - every rain streak and drop in the air, and any strings "
        "or curtains of water hanging off heads, hands and shoulders - and change nothing else. The people stay "
        "exactly as they are: the same faces, expressions, open mouths, clothes and poses, with damp skin and wet "
        "hair. Wet ground and wet surfaces stay wet. Every light, glow and haze stays exactly as it is.{keep} Same "
        "framing, same colours, same darkness. Photorealistic film still.")


def one(cfg, sid, keep):
    s = boardio.shot(sid)
    out = cfg.shoot / "dry" / f"{sid}.png"
    if out.is_file():
        return f"{sid} already there"
    k = f" {keep.strip()}" if keep else ""
    r = gpt_image(out, EDIT.format(keep=k), [cfg.at_root(s["start_frame"])])
    said = ((r.stdout or "") + (r.stderr or ""))[-200:]
    return f"{time.strftime('%H:%M:%S')} {sid} {'ok' if out.is_file() else 'FAILED: ' + said}"


def attach(cfg, ids):
    b = boardio.by_id()
    for sid in ids:
        src = cfg.shoot / "dry" / f"{sid}.png"
        if not src.is_file():
            print(sid, "has no dry picture")
            continue
        if b[sid].get("status") != "frames":
            print(sid, "is", b[sid].get("status"), ": left alone")
            continue
        shutil.copyfile(src, cfg.shoot / f"{sid}_dry.png")              # attach --tag dry reads shoot/<ID>_dry.png
        if src.with_suffix(".json").is_file():
            shutil.copyfile(src.with_suffix(".json"), cfg.shoot / f"{sid}_dry.json")
        r = config.run_tool("board.attach", [sid, "--tag", "dry", "--note",
                                             "Frame made dry of falling rain: the rain goes on as its own layer over "
                                             "the take."], capture_output=True, text=True)
        print(((r.stdout or "") + (r.stderr or "")).strip()[-160:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", help="shot ids, comma separated")
    ap.add_argument("--attach", action="store_true", help="put the dry pictures made earlier on the board")
    ap.add_argument("--par", type=int, default=3, help="edits made at once")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    ids = boardio.ids(a.ids)
    if a.attach:
        attach(cfg, ids)
        return
    keep = config.film("dry")
    (cfg.shoot / "dry").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.par) as ex:
        for line in ex.map(lambda sid: one(cfg, sid, keep.get(sid, "")), ids):
            print(line, flush=True)


if __name__ == "__main__":
    main()
