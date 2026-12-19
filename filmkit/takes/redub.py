"""Stage 2 mouth pass (a two-stage lipsync): a finished take keeps its body, camera and scene, and LTX 2.5 redraws ONLY
the mouth and jaw, driven by the isolated voice plus the sung words in the prompt.

  python -m filmkit.takes.redub prep <take.mp4> <name> [--start 0.33] [--frames 113] [--pad 1.8] [--toward 0.1]
                                     [--voice <wav> --voice-at 0.6]
  python -m filmkit.takes.redub run  <name> --prompt "<the picture, how the person sings, the words in quotes>"
                                     [--seed 7] [--queue] [--after "<marker line>" <file>] [--out <clip.mp4>]

Run with ComfyUI's Python (COMFY_PYTHON): prep finds faces with InsightFace.

prep (no graphics card): finds the face in every frame, picks ONE fixed window round the head (so nothing jitters),
enlarges it to 1280x704 so the model gets a close-up to work on, and draws an ellipse over mouth, chin and jaw in
every frame. Writes <out>/cut/redub/<name>/src.mp4, mask.mp4, prep.json and a preview sheet with the ellipse drawn on.
Look at the sheet before spending card time.

run: LTX 2.5 distilled, its models taken from the workflows repo's LTX lipsync graph (config.graph_name("ltx_lipsync")).
The window is encoded as it is; only the tokens under the ellipse are noised and redrawn, the rest of the picture and
the whole voice are held (the same mechanism that holds a start frame). The result is shrunk back and laid into the
ORIGINAL take through a soft matte, so every pixel outside the mouth is still the first model's. Output: the take's
own size, the frames prep chose, the take's sound. --after waits until a marker line appears in a file (a batch log).

--voice: the take's own sound is used unless a voice file is given (--voice-at: where in the TAKE that file starts).
The licence-gated "in/outpainting" add-on for LTX is NOT needed for this route.

Result so far: on the shots it was tried on, the redrawn mouth was not clearly better than a new take; keep it for a
take whose performance is right and whose mouth alone is off.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from filmkit import comfy, config, faces

W, H, FPS = 1280, 704, 24
# node ids of the LTX 2.5 lipsync graph whose loaders, sampler, sigmas and negative prompt this pass reuses
LTX_MODEL, LTX_CLIP, LTX_VAE, LTX_AUDIO_VAE = "230", "228", "229", "227"
LTX_NEGATIVE, LTX_SAMPLER, LTX_SIGMAS = "217", "208", "239"


def out_dir(name):
    return config.get().cut / "redub" / name


def read(path, f0=0, n=0):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    fr = []
    while not n or len(fr) < n:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return fr


def smooth(v, k=7):
    v = np.asarray(v, np.float64)
    idx = np.arange(len(v))
    good = ~np.isnan(v)
    if not good.any():
        sys.exit("no face found in the take")
    v = np.interp(idx, idx[good], v[good])
    pad = np.pad(v, k // 2, mode="edge")
    med = np.array([np.median(pad[i:i + k]) for i in range(len(v))])          # a jump of one frame is a bad detection
    ker = np.exp(-0.5 * (np.arange(-k, k + 1) / (k / 2.0)) ** 2)
    ker /= ker.sum()
    return np.convolve(np.pad(med, k, mode="edge"), ker, mode="valid")


def ellipse(shape, cx, cy, rx, ry):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(round(cx)), int(round(cy))), (int(round(rx)), int(round(ry))), 0, 0, 360, 255, -1)
    return m


def write(frames, path, audio=None, crf=6):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-"]
    if audio:
        cmd += ["-i", str(audio)]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"] if audio else ["-an"]
    p = subprocess.Popen(cmd + [str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit(f"ffmpeg failed writing {path}")


def prep(a):
    d = out_dir(a.name)
    d.mkdir(parents=True, exist_ok=True)
    f0 = int(round(a.start * FPS))
    fr = read(a.take, f0, a.frames)
    n = (len(fr) - 1) // 8 * 8 + 1                                            # the model wants 8n+1 frames
    fr = fr[:n]
    hs, ws = fr[0].shape[:2]
    app = faces.load(["detection", "landmark_2d_106"])
    bx, by, bh, lx, ly = [], [], [], [], []
    for f in fr:
        fc = faces.biggest(app, f)
        if fc is None:
            for v in (bx, by, bh, lx, ly):
                v.append(np.nan)
            continue
        lips = fc.landmark_2d_106[52:72]
        bx.append((fc.bbox[0] + fc.bbox[2]) / 2)
        by.append((fc.bbox[1] + fc.bbox[3]) / 2)
        bh.append(fc.bbox[3] - fc.bbox[1])
        lx.append(lips[:, 0].mean())
        ly.append(lips[:, 1].mean())
    found = int(np.sum(~np.isnan(np.array(bh))))
    s = float(np.nanmedian(bh))                                               # the face height: the unit for everything
    lx, ly = smooth(lx), smooth(ly)
    ch = int(min(hs, max(264, a.pad * s))) // 2 * 2
    cw = int(round(ch * W / H)) // 2 * 2
    if cw > ws:
        cw = ws // 2 * 2
        ch = int(round(cw * H / W)) // 2 * 2
    cx, cy = float(np.nanmedian(bx)), float(np.nanmedian(by)) + 0.08 * s
    x0 = int(min(max(0, cx - cw / 2), ws - cw))
    y0 = int(min(max(0, cy - ch / 2), hs - ch))
    k = W / cw                                                                # how much the window is enlarged
    rx, ry = a.rx * s, a.ry * s
    travel = float(max(lx.max() - lx.min(), ly.max() - ly.min()) / s)
    # in profile the lips sit at the front edge of the face: slide the ellipse back onto the jaw
    side = a.toward * s * float(np.sign(np.nanmedian(bx) - np.median(lx)))
    src, msk = [], []
    for i, f in enumerate(fr):
        src.append(cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_LANCZOS4))
        m = ellipse((H, W), (lx[i] + side - x0) * k, (ly[i] + a.down * s - y0) * k, rx * k, ry * k)
        msk.append(cv2.merge([m, m, m]))
    wav = d / "voice.wav"
    if a.voice:                                                               # a voice file that starts at --voice-at
        off = a.start - a.voice_at
        pre = ["-ss", f"{off:.4f}"] if off >= 0 else []
        flt = [] if off >= 0 else ["-af", f"adelay={int(round(-off * 1000))}:all=1"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *pre, "-i", a.voice, *flt, "-t", f"{n / FPS:.4f}",
                        "-ar", "48000", "-ac", "1", str(wav)], check=True)
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{f0 / FPS:.4f}", "-i", a.take, "-t", f"{n / FPS:.4f}",
                        "-vn", "-ar", "48000", "-ac", "1", str(wav)], check=True)
    write(src, d / "src.mp4", wav)
    write(msk, d / "mask.mp4")
    meta = {"take": str(Path(a.take).resolve()), "f0": f0, "frames": n, "window": [x0, y0, cw, ch],
            "enlarged": round(k, 3), "face_height": round(s, 1),
            "lips": [[round(float(x), 1), round(float(y), 1)] for x, y in zip(lx, ly)],
            "rx": round(rx, 1), "ry": round(ry, 1), "down": round(a.down * s, 1), "side": round(side, 1),
            "faces_found": found, "head_travel": round(travel, 3)}
    (d / "prep.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    tiles = []
    for i in np.linspace(0, n - 1, 6).astype(int):
        t = src[i].copy()
        c = cv2.findContours(msk[i][:, :, 0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(t, c, -1, (0, 255, 255), 2)
        cv2.putText(t, f"f{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles.append(cv2.resize(t, (640, 352)))
    cv2.imwrite(str(d / "prep_sheet.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"prep {a.name}: {n} frames from frame {f0}; face found in {found}/{n}; window {cw}x{ch} at ({x0},{y0}), "
          f"enlarged x{k:.2f}; mouth ellipse {2 * rx * k:.0f}x{2 * ry * k:.0f} px in the window; the mouth travels "
          f"{travel:.2f} of a face height")
    if travel > 0.35:
        print("  NOTE: the head travels a lot for one fixed window; check the sheet")


def graph(d, prompt, seed, prefix):
    b = comfy.load_graph(config.graph_name("ltx_lipsync"))   # model names, sigmas, negative: as the voice graph has

    def vid(p):
        return {"class_type": "VHS_LoadVideoPath", "inputs": {
            "video": str(p), "force_rate": 0, "custom_width": 0, "custom_height": 0, "frame_load_cap": 0,
            "skip_first_frames": 0, "select_every_nth": 1}}
    return {
        "1": vid(d / "src.mp4"), "2": vid(d / "mask.mp4"),
        "3": {"class_type": "ImageToMask", "inputs": {"image": ["2", 0], "channel": "red"}},
        "10": b[LTX_MODEL], "11": b[LTX_CLIP], "12": b[LTX_VAE], "13": b[LTX_AUDIO_VAE],
        "20": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["11", 0]}},
        "21": {"class_type": "CLIPTextEncode", "inputs": {"text": b[LTX_NEGATIVE]["inputs"]["text"],
                                                          "clip": ["11", 0]}},
        "22": {"class_type": "LTXVConditioning", "inputs": {"positive": ["20", 0], "negative": ["21", 0],
                                                            "frame_rate": float(FPS)}},
        "30": {"class_type": "VAEEncodeTiled", "inputs": {"pixels": ["1", 0], "vae": ["12", 0], "tile_size": 512,
                                                          "overlap": 64, "temporal_size": 500, "temporal_overlap": 64}},
        "31": {"class_type": "LTXVSetVideoLatentNoiseMasks", "inputs": {"samples": ["30", 0], "masks": ["3", 0]}},
        "40": {"class_type": "LTXVAudioVAEEncode", "inputs": {"audio": ["1", 2], "audio_vae": ["13", 0]}},
        "41": {"class_type": "SolidMask", "inputs": {"value": 0, "width": W, "height": H}},
        "42": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["40", 0], "mask": ["41", 0]}},   # voice held
        "50": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["31", 0], "audio_latent": ["42", 0]}},
        "51": {"class_type": "LTXVDualCFGGuider", "inputs": {"model": ["10", 0], "positive": ["22", 0],
                                                             "negative": ["22", 1], "video_cfg": 1.0,
                                                             "audio_cfg": 1.0}},
        "52": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "53": b[LTX_SAMPLER], "54": b[LTX_SIGMAS],
        "55": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["52", 0], "guider": ["51", 0],
                                                                 "sampler": ["53", 0], "sigmas": ["54", 0],
                                                                 "latent_image": ["50", 0]}},
        "56": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["55", 1]}},
        "57": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["56", 0], "vae": ["12", 0], "tile_size": 768,
                                                          "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "58": {"class_type": "SaveImage", "inputs": {"images": ["57", 0], "filename_prefix": prefix}},
    }


def run(a):
    cfg = config.get()
    d = out_dir(a.name)
    meta = json.loads((d / "prep.json").read_text(encoding="utf-8"))
    if a.after:
        while a.after[0] not in Path(a.after[1]).read_text(encoding="utf-8", errors="replace"):
            time.sleep(15)
    comfy.start(wait=a.queue)
    stamp = time.strftime("%H%M%S")
    prefix = cfg.comfy_prefix("redub", f"{a.name}_s{a.seed}_{stamp}")
    t0 = time.time()
    pid = comfy.queue(graph(d, a.prompt, a.seed, prefix))
    h = comfy.wait(pid, poll=5)
    bad = comfy.failed(h)
    if bad:
        sys.exit("FAILED " + json.dumps(bad)[-1500:])
    imgs = sorted(comfy.outputs(h, ("images",)), key=lambda f: f["filename"])
    gen = [cv2.imread(str(cfg.comfy_output / f.get("subfolder", "") / f["filename"])) for f in imgs]
    x0, y0, cw, ch = meta["window"]
    k = W / cw
    orig = read(meta["take"], meta["f0"], meta["frames"])
    n = min(len(gen), len(orig))
    out = []
    grow = int(round(0.07 * meta["face_height"] * k)) | 1                     # the matte reaches past the redrawn
    for i in range(n):                                                        # tokens, then fades
        lx, ly = meta["lips"][i]
        m = ellipse((H, W), (lx + meta.get("side", 0) - x0) * k, (ly + meta["down"] - y0) * k, meta["rx"] * k + grow,
                    meta["ry"] * k + grow)
        m = cv2.GaussianBlur(m, (0, 0), grow * 0.6).astype(np.float32) / 255.0
        small = cv2.resize(gen[i], (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
        ms = cv2.resize(m, (cw, ch), interpolation=cv2.INTER_AREA)[:, :, None]
        f = orig[i].copy()
        win = f[y0:y0 + ch, x0:x0 + cw].astype(np.float32)
        f[y0:y0 + ch, x0:x0 + cw] = np.clip(small * ms + win * (1 - ms) + 0.5, 0, 255).astype(np.uint8)
        out.append(f)
    dst = Path(a.out) if a.out else d / f"{a.name}_s{a.seed}_{stamp}.mp4"
    write(out, dst, d / "voice.wav", crf=10)
    write(gen[:n], d / f"window_s{a.seed}_{stamp}.mp4", d / "voice.wav", crf=10)   # the model's own close-up: teeth
    dst.with_suffix(".json").write_text(json.dumps({
        "take": meta["take"], "from_frame": meta["f0"], "frames": n, "seed": a.seed, "prompt": a.prompt,
        "model": "LTX 2.5 distilled, masked redraw of mouth and jaw", "seconds": round(time.time() - t0)},
        indent=1), encoding="utf-8")
    print(f"redub: {n} frames in {time.time() - t0:.0f}s -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_args(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="find the face, choose the window, draw the mouth ellipse (CPU)")
    p.add_argument("take")
    p.add_argument("name")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--pad", type=float, default=1.8, help="window height in face heights")
    p.add_argument("--rx", type=float, default=0.34, help="ellipse half-width, in face heights")
    p.add_argument("--ry", type=float, default=0.30, help="ellipse half-height, in face heights")
    p.add_argument("--down", type=float, default=0.06, help="ellipse centre below the lips, in face heights")
    p.add_argument("--toward", type=float, default=0.0,
                   help="slide the ellipse toward the middle of the face (profile shots), in face heights")
    p.add_argument("--voice", default="")
    p.add_argument("--voice-at", type=float, default=0.0)
    r = sub.add_parser("run", help="redraw the mouth on LTX 2.5 and lay it into the take")
    r.add_argument("name")
    r.add_argument("--prompt", required=True)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--queue", action="store_true", help="wait in line behind what ComfyUI is doing")
    r.add_argument("--after", nargs=2, metavar=("MARKER", "FILE"))
    r.add_argument("--out", default="")
    a = ap.parse_args()
    config.from_args(a)
    (prep if a.cmd == "prep" else run)(a)


if __name__ == "__main__":
    main()
