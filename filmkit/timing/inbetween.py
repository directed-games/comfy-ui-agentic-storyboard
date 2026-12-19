"""In-between frames for a take that is going to be sped up a lot: RIFE (ckpts/rife/rife49.pth, installed with
comfyui-frame-interpolation) through ComfyUI, written at N times the take's frame rate.

  python -m filmkit.timing.inbetween <take.mp4> <out.mp4> [--x 4] [--rate 24]

Why: timing/retime.py makes the blur of a fast move from the frames it skips. Above about 2x, on something that
crosses a lot of the picture between two frames (a fist pumped close to the lens), its own optical flow cannot follow,
and the "blur" is two to four sharp copies of the fist - a strobe, not a shutter. With real in-between frames (4 per
frame) the same speed-up averages thirteen positions and reads as motion blur. The out file has the take's length in
SECONDS (96 frames a second for --x 4 on a 24 fps take), so the parts given to timing/actioncut.py stay the same;
retime.py reads the frame rate and allows for the blur the frames already carry. Refuses while ComfyUI is busy.
"""
import argparse
import json
import sys
import time
import urllib.parse
from pathlib import Path

from filmkit import comfy, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("out")
    ap.add_argument("--x", type=int, default=4, help="frames per source frame")
    ap.add_argument("--rate", type=float, default=0, help="the take's frame rate (default: the film's, --fps)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    comfy.start(wait=False)
    take = Path(a.take).resolve()
    rate = a.rate or cfg.fps
    info = comfy.api("/object_info/" + urllib.parse.quote("RIFE VFI"), timeout=60)["RIFE VFI"]["input"]["required"]
    rife = {k: v[1]["default"] for k, v in info.items() if len(v) > 1 and isinstance(v[1], dict) and "default" in v[1]}
    rife.update({"ckpt_name": "rife49.pth", "frames": ["1", 0], "multiplier": a.x, "fast_mode": False,
                 "ensemble": True, "scale_factor": 1.0})
    g = {"1": {"class_type": "VHS_LoadVideoPath", "inputs": {
             "video": str(take), "force_rate": 0, "custom_width": 0, "custom_height": 0, "frame_load_cap": 0,
             "skip_first_frames": 0, "select_every_nth": 1}},
         "2": {"class_type": "RIFE VFI", "inputs": rife},
         "3": {"class_type": "VHS_VideoCombine", "inputs": {
             "images": ["2", 0], "frame_rate": float(rate) * a.x, "loop_count": 0,
             "filename_prefix": f"inbetween_{take.stem}", "format": "video/h264-mp4", "pix_fmt": "yuv420p", "crf": 6,
             "save_metadata": False, "trim_to_audio": False, "pingpong": False, "save_output": False}}}
    t0 = time.time()
    h = comfy.wait(comfy.queue(g), poll=3)
    bad = comfy.failed(h)
    if bad:
        sys.exit("FAILED " + json.dumps(bad)[:1200])
    f = [x for o in h["outputs"].values() for x in o.get("gifs", []) if x["filename"].endswith(".mp4")][0]
    data = comfy.view(dict(f, type=f.get("type", "temp")), timeout=300)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(data)
    print(f"inbetween: x{a.x} in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
