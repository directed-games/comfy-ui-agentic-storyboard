"""One photograph out of a stack of layers: a light re-render of a finished composite with H3. Needs ComfyUI.

A per-person stack (persons.py) is much better than one take of everyone, but it can still read as layers, like
90s effects work. Layers cut out and stacked keep their own light, edges and texture. Here the stacked clip is
encoded, noised part of the way and sampled back by the movement model (SDEdit: the sampler starts from the clip, not
from noise), so shadows, edges and grain are drawn once, for the whole picture, while every person keeps the movement
of their own take.

  python -m filmkit.layers.unify <clip.mp4> <out.mp4> --prompt "<the shot, as one picture>" [--sigmas 0.45,0.2,0.0]
                                 [--nostart] [--size 1248x704] [--seed 7] [--behind] [--keep-light]

--sigmas: where the re-render starts and its steps. 0.45 = light (texture, edges, shading); 0.6 = stronger (faces start
to be redrawn: check likeness). The clip is padded with its last frame to an H3 length (17k+5) and cut back.
--nostart: do not pin frame 0 to the clip's first frame. --keep-light: match the result's colour to the clip's.
--behind: queue behind whatever ComfyUI is doing (one job, never a batch).
The result is written to <out.mp4> at the clip's own size and length. The raw re-render is a test: it is deleted from
the tests folder after use. Small faces lose likeness in this pass: keepfaces.py lays them back from the stack.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import comfy, config
from filmkit.layers.common import FPS, frames, prefix, write
from filmkit.takes import h3

N_SIGMAS = "140:143"           # the movement graph's sigmas node (a string of sigmas)


def keep_light(res, src):
    """The clip's own colour on the re-render: Lab mean and spread, one correction for the whole clip."""
    a = np.concatenate([cv2.cvtColor(f, cv2.COLOR_BGR2LAB).reshape(-1, 3)[::37] for f in res]).astype(np.float32)
    b = np.concatenate([cv2.cvtColor(f, cv2.COLOR_BGR2LAB).reshape(-1, 3)[::37] for f in src]).astype(np.float32)
    k = np.clip(b.std(0) / np.maximum(a.std(0), 1e-3), 0.8, 1.25)
    off = b.mean(0) - a.mean(0) * k
    out = []
    for f in res:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) * k + off
        out.append(cv2.cvtColor(np.uint8(np.clip(lab, 0, 255)), cv2.COLOR_LAB2BGR))
    return out, k, off


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--sound", default="A quiet room.")
    ap.add_argument("--sigmas", default="0.45,0.2,0.0")
    ap.add_argument("--size", default="1248x704")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--nostart", action="store_true")
    ap.add_argument("--behind", action="store_true")
    ap.add_argument("--keep-light", action="store_true")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    src = frames(a.clip)
    n = len(src)
    if not n:
        sys.exit(f"nothing to read in {a.clip}")
    w, h = (int(x) for x in a.size.split("x"))
    length = max(39, -(-(n - 5) // 17) * 17 + 5)          # the H3 length that holds the clip
    name = f"unify_{Path(a.clip).stem}"
    g = h3.base_graph()
    ok, png = cv2.imencode(".png", cv2.resize(src[0], (w, h), interpolation=cv2.INTER_AREA))
    g[h3.N_START_IMAGE]["inputs"]["image"] = comfy.upload(png.tobytes(), f"{name}_start.png")
    vid = cfg.comfy_input / f"{name}.mp4"                 # LoadVideo only lists the root of ComfyUI's input folder
    shutil.copyfile(a.clip, vid)
    i2v = g[h3.N_I2V]["inputs"]
    i2v["width"], i2v["height"], i2v["length"] = w, h, length
    if a.nostart:
        i2v.pop("first_frame", None)
    i2v["prompt"] = h3.prompt(a.prompt, a.sound)
    g[h3.N_NOISE]["inputs"]["noise_seed"] = a.seed
    g[N_SIGMAS]["inputs"]["sigmas"] = a.sigmas
    g["U1"] = {"class_type": "LoadVideo", "inputs": {"file": vid.name}}
    g["U2"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["U1", 0]}}
    g["U3"] = {"class_type": "MiniMaxH3LatentLabVideoEncode",
               "inputs": {"vae": [h3.N_VAE, 0], "frames": ["U2", 0], "frame_fit": "crop_or_pad_last",
                          "resize_mode": "stretch", "target_av": [h3.N_I2V, 1]}}
    g["U4"] = {"class_type": "MiniMaxH3LatentLabReplaceStream",
               "inputs": {"av_latent": [h3.N_I2V, 1], "replacement": ["U3", 0], "fit_mode": "strict",
                          "alignment": "start", "denoise": 1.0, "stream": "video"}}
    g[h3.N_SAMPLER]["inputs"]["latent_image"] = ["U4", 0]
    g.pop(h3.N_AUDIO_DECODE, None)                        # picture only
    g[h3.N_CREATE_VIDEO]["inputs"].pop("audio", None)
    g[h3.N_SAVE]["inputs"]["filename_prefix"] = prefix("tests", "raw", name)
    meta = {"kind": "unify", "clip": a.clip, "size": [w, h], "length": length, "sigmas": a.sigmas, "seed": a.seed,
            "start": not a.nostart, "prompt": i2v["prompt"]}
    out = h3.run(g, name, meta, behind=a.behind)
    vid.unlink(missing_ok=True)
    if not out:
        sys.exit("the re-render failed")
    H, W = src[0].shape[:2]
    res = [cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in frames(out)[:n]]
    if len(res) < n:
        sys.exit(f"the re-render is short: {len(res)} of {n} frames")
    note = ""
    if a.keep_light:
        res, k, off = keep_light(res, src)
        note = f" | colour matched to the clip: spread x{k[0]:.2f}, light {off[0]:+.1f}"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write(a.out, res, FPS)
    made = json.loads(Path(out).with_suffix(".json").read_text(encoding="utf-8")).get("comfy_file")
    left = [Path(out), Path(out).with_suffix(".json")] + ([cfg.comfy_output / made] if made else [])
    for f in left:                                        # the raw take is a test: not left in the output
        try:
            f.unlink(missing_ok=True)
        except OSError:                                   # Windows may still hold it: it is only tidying
            pass
    d = float(np.mean([np.abs(res[i].astype(np.float32) - src[i]).mean() for i in range(0, n, 6)]))
    print(f"{a.clip} -> {a.out}: {n} frames, sigmas {a.sigmas}; differs from the stack by {d:.1f} of 255 a pixel{note}")


if __name__ == "__main__":
    main()
