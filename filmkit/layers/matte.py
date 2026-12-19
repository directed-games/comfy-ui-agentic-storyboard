"""Cut the subject out of a take, frame by frame, or out of a still (BiRefNet, on a running ComfyUI).

    python -m filmkit.layers.matte take.mp4  take_matte.mp4  [--start 0] [--seconds 0] [--wait] [--size 1280x720]
    python -m filmkit.layers.matte frame.png frame_mask.png

The matte is a grey clip (or picture): white where the subject is. comp.py lays the take over a new background with it;
plate.py uses the still's mask to wipe the subject off a frame. For layered shots whose foreground moves a per-frame
matte is needed: a static one misses a person who moves.

--start/--seconds cut the clip first, so the matte matches the trimmed piece frame for frame.
--wait (or --queue) queues behind whatever ComfyUI is doing; without it the tool refuses while ComfyUI is busy (run
`python -m filmkit.comfy giveway` first when a render chain is running, as the layered-shot tools do).

Uses ComfyUI's own LoadBackgroundRemovalModel and RemoveBackground nodes with birefnet.safetensors (folder
models/background_removal), and VideoHelperSuite's VHS_LoadVideoPath to read a clip, so the clip's path must be one the
ComfyUI machine can open. The frames ComfyUI saves stay in its output folder under <board output>/matte/.

The model keeps the one figure it finds most striking: two people at once, a thin prop in a hand once it darkens, or
a dark, out-of-focus head in the foreground can be dropped. Look at the matte. A re-rendered take needs its matte made
again: a matte from another take of the same shot does not fit.
"""
import argparse
import io
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from filmkit import clips, comfy, config
from filmkit.layers.common import prefix

STILLS = {".png", ".jpg", ".jpeg", ".webp"}


def graph(loader, tag):
    return {"1": loader,
            "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
            "3": {"class_type": "RemoveBackground",
                  "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0], "resolution": 1024}},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": prefix("matte", tag)}}}


def piece(src, start, seconds, tmp):
    """The stretch of the clip the matte is for, as its own file (so the matte matches it frame for frame)."""
    out = Path(tmp) / "piece.mp4"
    cut = ["-ss", f"{start:.3f}"] + (["-t", f"{seconds:.3f}"] if seconds else [])
    subprocess.run(["ffmpeg", "-v", "error", "-y", *cut, "-i", str(src), "-an", "-c:v", "libx264", "-crf", "8",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="a clip, or a still")
    p.add_argument("out", help="matte clip (.mp4), or mask picture for a still")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the clip the matte starts")
    p.add_argument("--seconds", type=float, default=0.0, help="length to matte (0 = to the end)")
    p.add_argument("--wait", "--queue", dest="wait", action="store_true", help="queue behind whatever ComfyUI is doing")
    p.add_argument("--size", help="WxH of the matte clip (default: the take's own size)")
    p.add_argument("--timeout", type=int, default=1800)
    config.add_args(p, only={"comfy_url", "root", "board", "boards", "out", "comfy_output"})
    args = p.parse_args()
    config.from_args(args)
    src = Path(args.source).resolve()
    tag = f"{Path(args.out).stem[:40]}_{time.strftime('%H%M%S')}"
    comfy.start(args.wait)
    t0 = time.time()
    if src.suffix.lower() in STILLS:
        loader = {"class_type": "LoadImage", "inputs": {"image": comfy.upload(src, src.name)}}
        saved = comfy.run_images(graph(loader, tag), args.timeout)
        mask = Image.open(io.BytesIO(saved[0][1])).convert("L").resize(Image.open(src).size, Image.BILINEAR)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        mask.save(args.out)
        cover = float((np.asarray(mask) > 127).mean())
        print(f"{args.out}: mask of {src.name}, the subject covers {cover:.0%} of the frame ({time.time() - t0:.0f}s)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        use = piece(src, args.start, args.seconds, tmp) if (args.start or args.seconds) else src
        info = clips.probe(use)
        w, h = (int(v) for v in args.size.split("x")) if args.size else (info["width"], info["height"])
        loader = {"class_type": "VHS_LoadVideoPath", "inputs": {"video": str(use), "force_rate": 0, "custom_width": 0,
                                                                "custom_height": 0, "frame_load_cap": 0,
                                                                "skip_first_frames": 0, "select_every_nth": 1}}
        saved = comfy.run_images(graph(loader, tag), args.timeout)
    frames = np.stack([np.asarray(Image.open(io.BytesIO(data)).convert("L").resize((w, h), Image.BILINEAR))
                       for _, data in saved])
    clips.write(args.out, frames, fps=round(info["fps"]), crf=10, gray=True)
    cover = float((frames > 127).mean())
    note = "" if len(frames) == info["frames"] else f" (the take has {info['frames']})"
    print(f"{args.out}: {len(frames)} frames{note}, the subject covers {cover:.0%} of the frame "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
