"""One kind of thing cut out of a clip by naming it, tracked through every frame: SAM 3 through ComfyUI
(CheckpointLoaderSimple sam3.1_multiplex_fp16 -> CLIPTextEncode -> SAM3_VideoTrack -> SAM3_TrackToMask).

  python -m filmkit.layers.samtrack <clip.mp4> "<what to cut out>" <out_matte.mp4> [--objects "0,2"] [--max 4]
                                    [--thr 0.5] [--wait] [--ckpt sam3.1_multiplex_fp16.safetensors]

For when the plain cut-out (matte.py, BiRefNet) is no use because it takes every person at once, and a difference
against a clean plate is no use because the person is as dark as what is behind them (a black-clad figure in a black
alley). Name the thing plainly ("police officer wearing a black helmet"). With no --objects every tracked object is
in the matte; look at the result, and if it holds more than you want, keep the right ones by position afterwards or
ask again with --objects. The matte is a grey video the clip's size (white = the thing). Refuses while ComfyUI is
busy, unless --wait.
"""
import argparse
import subprocess
import tempfile
import time
from pathlib import Path

from filmkit import comfy, config
from filmkit.layers.common import prefix


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("what")
    ap.add_argument("out")
    ap.add_argument("--objects", default="", help="indices of the tracked objects to keep, e.g. 0,2 (default: all)")
    ap.add_argument("--max", type=int, default=4)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--wait", action="store_true", help="queue behind whatever ComfyUI is doing")
    ap.add_argument("--ckpt", default="sam3.1_multiplex_fp16.safetensors")
    config.add_args(ap, only={"comfy_url", "root", "board", "boards", "out", "comfy_output"})
    a = ap.parse_args()
    config.from_args(a)
    comfy.start(a.wait)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        piece = Path(tmp) / "piece.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.clip, "-an", "-c:v", "libx264", "-crf", "8",
                        "-pix_fmt", "yuv420p", str(piece)], check=True)
        tag = f"{Path(a.out).stem}_{time.strftime('%H%M%S')}"
        g = {"1": {"class_type": "VHS_LoadVideoPath",
                   "inputs": {"video": str(piece), "force_rate": 0, "custom_width": 0, "custom_height": 0,
                              "frame_load_cap": 0, "skip_first_frames": 0, "select_every_nth": 1}},
             "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": a.ckpt}},
             "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": a.what}},
             "4": {"class_type": "SAM3_VideoTrack", "inputs": {"images": ["1", 0], "model": ["2", 0],
                                                               "detection_threshold": a.thr, "max_objects": a.max,
                                                               "detect_interval": 1, "conditioning": ["3", 0]}},
             "5": {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": ["4", 0], "object_indices": a.objects}},
             "6": {"class_type": "MaskToImage", "inputs": {"mask": ["5", 0]}},
             "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix("matte", tag)}}}
        saved = comfy.run_images(g, timeout=None)        # a long clip tracks for a long time: no limit
        d = Path(tmp) / "m"
        d.mkdir()
        for i, (_, data) in enumerate(saved):
            (d / f"{i:05d}.png").write_bytes(data)
        probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "csv=p=0", "-show_entries"]
        fps = subprocess.run(probe + ["stream=r_frame_rate", a.clip], capture_output=True,
                             text=True).stdout.strip() or "24"
        w, hgt = subprocess.run(probe + ["stream=width,height", a.clip], capture_output=True,
                                text=True).stdout.strip().split(",")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", str(d / "%05d.png"), "-vf",
                        f"scale={w}:{hgt}", "-c:v", "libx264", "-crf", "6", "-pix_fmt", "yuv420p", a.out], check=True)
    print(f"samtrack: {len(saved)} frames in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
