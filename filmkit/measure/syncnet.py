"""Lip sync, measured with SyncNet (Chung & Zisserman 2016; the original `syncnet_v2.model`, expected at
<models>/lipsync_eval/syncnet_v2.model) - the same measure lipsync papers report as LSE-C (confidence) and the AV
offset. Runs on the CPU: the card is left to ComfyUI.

  python -m filmkit.measure.syncnet [IDs | file.mp4 ...] [--all-takes] [--json out.json] [--model syncnet_v2.model]
  (ComfyUI's Python: COMFY_PYTHON - torch, scipy, insightface)

For each take: the video at 25 fps, the face found on every frame (InsightFace), cropped the way SyncNet was trained
(syncnet_python's crop: box centre, 0.4 crop scale, grey padding), 5-frame windows against 0.2 s of MFCC of the take's
own audio, at every shift of up to 15 frames (0.6 s) either way.
  offset  frames at 25 fps by which the MOUTH RUNS BEHIND the voice (negative: ahead). Good: -1..+1.
  conf    how clearly the mouth matches the voice at that offset (LSE-C). Real talking footage ~6-8; good lipsync
          models 6-9; below ~3 the mouth is not really following the words.
It measures, it does not hear: the director's ear decides.

measure/syncfilm_sn.py runs the same measure on the film as cut, against the isolated voice.
"""
import argparse
import decimal
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config

VSHIFT = 15
_S = None


def model_path():
    """Where the SyncNet weights are: <models>/lipsync_eval/syncnet_v2.model."""
    return config.get().models / "lipsync_eval" / "syncnet_v2.model"


def _cpu_only():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # never touch the card the renders are using


def _make_s():
    """SyncNet's network (syncnet_python's SyncNetModel.S), defined when first asked for: torch loads lazily."""
    _cpu_only()
    import torch.nn as nn

    class S(nn.Module):
        def __init__(self, num_layers_in_fc_layers=1024):
            super().__init__()
            self.netcnnaud = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(1, 1), stride=(1, 1)),
                nn.Conv2d(64, 192, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)), nn.BatchNorm2d(192),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(3, 3), stride=(1, 2)),
                nn.Conv2d(192, 384, kernel_size=(3, 3), padding=(1, 1)), nn.BatchNorm2d(384), nn.ReLU(inplace=True),
                nn.Conv2d(384, 256, kernel_size=(3, 3), padding=(1, 1)), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),
                nn.Conv2d(256, 512, kernel_size=(5, 4), padding=(0, 0)), nn.BatchNorm2d(512), nn.ReLU())
            self.netfcaud = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                          nn.Linear(512, num_layers_in_fc_layers))
            self.netfclip = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                          nn.Linear(512, num_layers_in_fc_layers))
            self.netcnnlip = nn.Sequential(
                nn.Conv3d(3, 96, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=0), nn.BatchNorm3d(96),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
                nn.Conv3d(96, 256, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)), nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
                nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
                nn.Conv3d(256, 512, kernel_size=(1, 6, 6), padding=0), nn.BatchNorm3d(512), nn.ReLU(inplace=True))

        def forward_aud(self, x):
            return self.netfcaud(self.netcnnaud(x).view(x.size(0), -1))

        def forward_lip(self, x):
            return self.netfclip(self.netcnnlip(x).view(x.size(0), -1))

    return S


def __getattr__(name):
    """`syncnet.S` is the network class, built on first use (so importing this module does not import torch)."""
    global _S
    if name == "S":
        if _S is None:
            _S = _make_s()
        return _S
    raise AttributeError(name)


def load_net(path=None):
    """The SyncNet network with its weights, on the CPU, in eval mode."""
    _cpu_only()
    import torch
    p = Path(path or model_path())
    if not p.is_file():
        sys.exit(f"no SyncNet weights at {p} (syncnet_v2.model from syncnet_python; --model or COMFY_MODELS)")
    net = __getattr__("S")()
    net.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True))
    net.eval()
    return net


# ---- MFCC exactly as python_speech_features 0.6 (its defaults), which SyncNet was trained on
def _round(n):
    return int(decimal.Decimal(n).quantize(decimal.Decimal("1"), rounding=decimal.ROUND_HALF_UP))


def mfcc(sig, sr=16000, winlen=0.025, winstep=0.01, numcep=13, nfilt=26, nfft=512, preemph=0.97, ceplifter=22):
    from scipy.fftpack import dct
    sig = np.append(sig[0], sig[1:] - preemph * sig[:-1])
    flen, fstep = _round(winlen * sr), _round(winstep * sr)
    n = 1 if len(sig) <= flen else 1 + int(math.ceil((len(sig) - flen) / fstep))
    pad = np.concatenate((sig, np.zeros(int((n - 1) * fstep + flen) - len(sig))))
    idx = np.tile(np.arange(flen), (n, 1)) + np.tile(np.arange(0, n * fstep, fstep), (flen, 1)).T
    frames = pad[idx.astype(np.int64)]
    ps = 1.0 / nfft * np.square(np.abs(np.fft.rfft(frames, nfft)))
    energy = ps.sum(1)
    energy = np.where(energy == 0, np.finfo(float).eps, energy)

    def hz2mel(hz):
        return 2595 * np.log10(1 + hz / 700.0)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595.0) - 1)
    pts = np.linspace(hz2mel(0), hz2mel(sr / 2), nfilt + 2)
    bins = np.floor((nfft + 1) * mel2hz(pts) / sr)
    fb = np.zeros([nfilt, nfft // 2 + 1])
    for j in range(nfilt):
        for i in range(int(bins[j]), int(bins[j + 1])):
            fb[j, i] = (i - bins[j]) / (bins[j + 1] - bins[j])
        for i in range(int(bins[j + 1]), int(bins[j + 2])):
            fb[j, i] = (bins[j + 2] - i) / (bins[j + 2] - bins[j + 1])
    feat = ps @ fb.T
    feat = np.where(feat == 0, np.finfo(float).eps, feat)
    feat = dct(np.log(feat), type=2, axis=1, norm="ortho")[:, :numcep]
    feat *= 1 + (ceplifter / 2.0) * np.sin(np.pi * np.arange(numcep) / ceplifter)
    feat[:, 0] = np.log(energy)
    return feat


def faces_25(app, path, tmp):
    """The take at 25 fps as SyncNet face crops (224x224, BGR as cv2 reads it), plus 16 kHz mono audio."""
    v, a = Path(tmp) / "v25.mp4", Path(tmp) / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-an", "-vf", "fps=25", "-c:v", "libx264", "-crf",
                    "12", str(v)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-acodec",
                    "pcm_s16le", str(a)], check=True)
    cap = cv2.VideoCapture(str(v))
    frames, boxes = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        fs = app.get(f)
        if fs:
            b = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).bbox
            boxes.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) / 2))
        else:
            boxes.append(None)
    cap.release()
    got = [i for i, x in enumerate(boxes) if x is not None]
    if len(got) < len(boxes) * 0.6:
        return None, None
    arr = np.array([boxes[min(got, key=lambda j: abs(j - i))] if boxes[i] is None else boxes[i]
                    for i in range(len(boxes))])
    from scipy.signal import medfilt
    arr = np.stack([medfilt(arr[:, k], kernel_size=13) if len(arr) >= 13 else arr[:, k] for k in range(3)], 1)
    crops, cs = [], 0.4
    for f, (x, y, s) in zip(frames, arr):
        bsi = int(s * (1 + 2 * cs))
        fp = np.pad(f, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
        my, mx = y + bsi, x + bsi
        face = fp[int(my - s):int(my + s * (1 + 2 * cs)), int(mx - s * (1 + cs)):int(mx + s * (1 + cs))]
        crops.append(cv2.resize(face, (224, 224)))
    from scipy.io import wavfile
    sr, audio = wavfile.read(str(a))
    return crops, audio.astype(np.float64)


def evaluate(net, crops, audio):
    """(offset, conf, min distance, per-window conf) or None when the clip is too short."""
    import torch
    im = np.stack(crops, axis=3)[None].transpose(0, 3, 4, 1, 2)          # 1 x 3 x T x 224 x 224
    imtv = torch.from_numpy(im.astype(np.float32))
    cc = torch.from_numpy(mfcc(audio).T[None, None].astype(np.float32))  # 1 x 1 x 13 x N (100/s)
    last = min(len(crops), math.floor(len(audio) / 640)) - 5
    if last < 2 * VSHIFT:
        return None
    imf, ccf = [], []
    with torch.no_grad():
        for i in range(0, last, 20):
            r = range(i, min(last, i + 20))
            imf.append(net.forward_lip(torch.cat([imtv[:, :, v:v + 5] for v in r], 0)))
            ccf.append(net.forward_aud(torch.cat([cc[:, :, :, v * 4:v * 4 + 20] for v in r], 0)))
    imf, ccf = torch.cat(imf, 0), torch.cat(ccf, 0)
    win = VSHIFT * 2 + 1
    ccp = torch.nn.functional.pad(ccf, (0, 0, VSHIFT, VSHIFT))
    dists = [torch.nn.functional.pairwise_distance(imf[[i], :].repeat(win, 1), ccp[i:i + win, :])
             for i in range(len(imf))]
    mdist = torch.mean(torch.stack(dists, 1), 1)
    minval, minidx = torch.min(mdist, 0)
    offset = VSHIFT - int(minidx)
    conf = float(torch.median(mdist) - minval)
    # per stretch of the take: is any part clearly worse?
    fd = np.stack([d[minidx].numpy() for d in dists])
    fconf = float(torch.median(mdist)) - fd
    return offset, conf, float(minval), fconf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", help="shot ids (comma separated) and/or .mp4 files")
    ap.add_argument("--all-takes", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--model", help="the SyncNet weights (default <models>/lipsync_eval/syncnet_v2.model)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    net = load_net(a.model)
    from filmkit import faces
    app = faces.load(["detection"])
    todo = []
    files = [w for w in a.what if w.lower().endswith(".mp4")]
    ids = set(boardio.ids([w for w in a.what if not w.lower().endswith(".mp4")]))
    for f in files:
        todo.append(("file", Path(f)))
    if ids or not files:
        for s in boardio.shots():
            if not boardio.is_sung(s) or (ids and s["id"] not in ids):
                continue
            takes = [t for t in s.get("takes") or [] if t["path"].endswith(".mp4") and not boardio.is_edit(t)]
            for t in (takes if a.all_takes else takes[-1:]):
                todo.append((s["id"], cfg.at_root(t["path"])))
    rows = []
    for sid, p in todo:
        with tempfile.TemporaryDirectory() as tmp:
            crops, audio = faces_25(app, p, tmp)
            if crops is None:
                print(f"{sid:7} {p.name[:46]:46} no face")
                continue
            r = evaluate(net, crops, audio)
        if r is None:
            print(f"{sid:7} {p.name[:46]:46} too short")
            continue
        off, conf, dmin, fconf = r
        verdict = "in sync" if abs(off) <= 1 and conf >= 5 else ("weak" if conf >= 3 else "NOT FOLLOWING")
        if abs(off) > 1 and conf >= 3:
            verdict = f"OFF by {off / 25:+.2f}s"
        print(f"{sid:7} {p.name[:46]:46} offset {off:+3d} fr ({off / 25:+.2f}s)  conf {conf:5.2f}  dist {dmin:5.2f}  "
              f"{verdict}")
        sys.stdout.flush()
        rows.append({"id": sid, "take": str(p), "offset": off, "conf": round(conf, 2), "dist": round(dmin, 2)})
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
