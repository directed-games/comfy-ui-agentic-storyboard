"""The effects pass: reads the assembled cut (edit/cut.py) and lays the film's effect plan on it by song time, then
muxes the song. Every effect is placed by the plan in film.json "fx" (schema below), never by code.

  python -m filmkit.edit.fx [--in cut/<board>_cut.mp4] [--out cut/<board>_fx.mp4] [--from 60 --to 100] [--bars]

Run it after the picture is right (edit/cut.py), on the whole film or on a stretch. To judge the edit and its effects
before the takes exist, build the cut from the start frames (`edit.cut --stills`) and run this on that: nothing moves
inside a shot, so what is judged is the timing of cuts and effects against the song.

The effects (film.json "fx"):
  pump          the warm lights of the picture bloom and the blacks dip on the song's own low hits (measured from
                the band stem, no_vocals.wav: the pump follows the track, not a grid), at a level per board section:
                {"sections": {"CHORUS 1": 0.5, "FINAL CHORUS": 1.0}, "ride": {"BREAKDOWN": [t0, t1]},
                 "off": [IDs], "fade_out": [IDs], "hue": 30}
                "ride": a section with no kick, where the lights ride the long bass notes instead (30-100 Hz level,
                instant attack, 150 ms release). "off": shots with no pump (where the band stops, titles). "fade_out":
                the pump dies away over the shot (a calm ending). "hue": the colour that blooms (degrees, 30 = amber).
  punch         [IDs] red and blue split for the first three frames of the shot (18, 9, 3 px): a shout, a face on a hit.
  tear_in       {ID: frames | {"frames": n, "weak": 0.5}} bands of the previous shot and this one, slipped sideways,
                cold and scan-lined: a cut between two feeds (a camera's picture and ours).
  dissolve_in   {ID: frames} a plain dissolve from the previous shot. Use rarely: a film with two reads as a choice.
  burn_in       {ID: frames} the warm light of the new shot arrives first and burns through the old one.
  glitch        [{"shot": ID, "at": song second}] four frames where the picture slips in slices and red and blue
                separate; without "at", on the shot's first frames (a tear across the cut).
  collapse_out  {ID: frames} a tube switched off over the last frames: the picture squashes to a bright line, the
                line shrinks to a point.
  fade_up       {ID: seconds} up from black over the shot's first seconds (a first bar).
  lid_out       {ID: frames} a black lid comes down over the last frames (a cut on a bass hit).
  to_black      {ID: {"from": frame, "frames": n}} the picture goes to black from that frame of the shot (a palm over
                the lens, then black for a stop in the band).
  black         [{"shot": ID, "until": song second} | {"shot": ID, "from": song second}] black for part of a shot.
  super         {"shot": ID, "words": "", "year": "", "words_at_beats": 1, "year_at_beats": 3}: small set-wide
                capitals typed on from a beat (two letters to a 16th note) low on the left, and a large line under
                them a figure to a 16th; both hold to the cut. Both default empty (nothing is drawn).
  surveillance  {ID: {...}} the picture as an outside camera sees it: cold, fine scan lines, thin boxes on faces,
                short lines of plain mono type. "mode": "lock" - one box snaps onto the biggest face, two lines type
                on beside it, a third blinks in the corner; "front_matte" (a matte clip, white = a person in front,
                placed at "front_at" [x, y]) keeps a figure standing in front of the screen in front of the box.
                "mode": "search" - faces are found on every frame and followed; a box snaps onto the person who
                matches "ref" (a reference picture), the first line types on and comes apart, the second blinks;
                then the face next to them (third line); then a box on every face (fourth line); then the boxes go
                and the scan lines fade: only the place. "design_frames": the length the timeline was written for (a
                shorter shot plays the same events faster). "lines": the text (search has defaults).
  bars          {"skip": [IDs], "open": {"shot": ID, "seconds": 1.765}} with --bars, a 2.39:1 letterbox (off by
                default: frames composed 16:9). "open": the bars slide away over the shot's first seconds (the frame
                opening on a drop). Shots made in the edit (kind POST) never get bars.

The surveillance boxes need InsightFace: run with ComfyUI's Python (COMFY_PYTHON) when the plan has "surveillance".
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from filmkit import boardio, config

COLD = np.array([0.75, 0.92, 1.0], np.float32)          # RGB
INK = (220, 235, 240)


def mono(size):
    """A monospaced font (the type of their camera, the supers)."""
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "cour.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
                  "/System/Library/Fonts"):
            try:
                return ImageFont.truetype(str(Path(d) / name), size)
            except OSError:
                pass
    return ImageFont.load_default()


# ------------------------------------------------------------------------------------------------- the song's low end
def kicks(band, t0, t1):
    """Low-end onsets of the band stem from t0 to t1: [(song second, strength 0..1)]. The rise is ~70 ms after the
    hit."""
    sr, hop = 4800, 48
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(max(0, t0 - 1)), "-t", str(t1 - t0 + 2), "-i",
                          str(band), "-af", "lowpass=f=90,lowpass=f=90", "-ac", "1", "-ar", str(sr),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    e = np.sqrt(np.convolve(x * x, np.ones(hop * 2) / (hop * 2), "same"))[::hop]
    d = np.maximum(e[2:] - e[:-2], 0)
    d /= np.percentile(d, 99.5) + 1e-9
    pk = [i for i in range(2, len(d) - 2) if d[i] > 0.30 and d[i] == d[max(0, i - 15):i + 16].max()]
    return [(max(0, t0 - 1) + (i + 1) * hop / sr - 0.07, min(1.0, float(d[i]))) for i in pk]


def bass(band, t0, t1):
    """The level of the song's low end (30-100 Hz) from t0 to t1, 0..1 against its own loudest moments, one value per
    10 ms: instant attack, 150 ms release. For a section with no kick, where the lights ride the long bass notes."""
    sr, hop = 4800, 48
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(band),
                          "-af", "highpass=f=30,lowpass=f=100,lowpass=f=100", "-ac", "1", "-ar", str(sr), "-f", "s16le",
                          "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    e = np.sqrt(np.convolve(x * x, np.ones(288) / 288, "same"))[::hop]
    k, v = float(np.exp(-(hop / sr) / 0.15)), 0.0
    for i, a in enumerate(e):
        v = float(a) if a > v else v * k + float(a) * (1 - k)
        e[i] = v
    return np.clip(e / (np.percentile(e, 99) + 1e-9), 0, 1), hop / sr


def decay(t, hits, tau):
    v = 0.0
    for h in hits:
        tk, a = h if isinstance(h, tuple) else (h, 1.0)
        if 0 <= t - tk < tau * 6:
            v = max(v, (0.6 + 0.4 * a) * float(np.exp(-(t - tk) / tau)))
    return v


# -------------------------------------------------------------------------------------------------------- effects
def warm_glow(img, hue=30):
    """The warm lights of a picture, spread: what the pump adds on a hit. Returns (glow, mask)."""
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    h, sat, val = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    m = np.clip(1 - np.abs(h - hue) / 26, 0, 1) * np.clip((sat - 0.25) * 3, 0, 1) * np.clip((val - 0.35) * 2.5, 0, 1)
    src = img * m[..., None]
    return cv2.GaussianBlur(src, (0, 0), 26) * 1.6 + cv2.GaussianBlur(src, (0, 0), 7) * 0.5, m


def fringe(img, px):
    if px < 1:
        return img
    out = img.copy()
    out[..., 0] = np.roll(img[..., 0], -px, axis=1)
    out[..., 2] = np.roll(img[..., 2], px, axis=1)
    return out


def tear(img, k, rng):
    """A glitch for a few frames: the picture slips sideways in slices and red and blue separate."""
    out = img.copy()
    y, H = 0, img.shape[0]
    while y < H:
        h = int(rng.integers(6, 64))
        if rng.random() < 0.6:
            out[y:y + h] = np.roll(img[y:y + h], int(rng.normal(0, 80 * k)), axis=1)
        y += h
    return fringe(out, round(20 * k))


def signal_tear(a, b, k, rng, weak=1.0):
    """Between two feeds: bands of the old picture and the new one, slipped, cold, scan-lined. k: 0 = old, 1 = new."""
    out = np.empty_like(a)
    y, H = 0, a.shape[0]
    while y < H:
        h = int(rng.integers(10, 90))
        src = b if rng.random() < k else a
        out[y:y + h] = np.roll(src[y:y + h], int(rng.normal(0, 60 * weak)), axis=1)
        y += h
    out = out * COLD
    out[::3] *= 0.72
    return fringe(out, round(6 * weak))


def collapse(img, k):
    """A tube switched off. k 0..1: the picture squashes to a bright line (to 0.6), the line shrinks to a point."""
    H, W = img.shape[:2]
    out = np.zeros_like(img)
    if k < 0.6:
        u = (k / 0.6) ** 2
        h2 = max(3, round(H * (1 - u)))
        sq = cv2.resize(img, (W, h2), interpolation=cv2.INTER_AREA)
        y = (H - h2) // 2
        out[y:y + h2] = np.clip(sq * (1 + 2.5 * u) + 0.25 * u, 0, 1)
    else:
        u = (k - 0.6) / 0.4
        w2 = max(6, round(W * (1 - u) ** 2))
        x = (W - w2) // 2
        out[H // 2 - 1:H // 2 + 2, x:x + w2] = 1.0
        out = np.clip(out + cv2.GaussianBlur(out, (0, 0), 6) * 2, 0, 1)
    return out


class Super:
    """Words and a line under them, typed on low on the left from a beat, holding to the cut (a place, a time)."""

    def __init__(self, plan, beat_frames, size):
        self.words, self.year = plan.get("words", ""), plan.get("year", "")
        self.beat = beat_frames
        self.words_at = round(beat_frames * plan.get("words_at_beats", 1))
        self.year_at = round(beat_frames * plan.get("year_at_beats", 3))
        self.W, self.H = size
        self.cache = {}

    def __call__(self, img, fs):
        W, H, b = self.W, self.H, self.beat
        nw = 0 if fs < self.words_at else min(len(self.words), 2 * (1 + int((fs - self.words_at) / (b / 4))))
        ny = 0 if fs < self.year_at else min(len(self.year), 1 + int((fs - self.year_at) / (b / 4)))
        if not (nw or ny):
            return img
        if (nw, ny) not in self.cache:
            im = Image.new("L", (W, H), 0)
            d = ImageDraw.Draw(im)
            small, big = mono(round(H * 0.042)), mono(round(H * 0.075))
            x = W * 0.075
            for ch in self.words[:nw]:
                d.text((x, H * 0.695), ch, font=small, fill=255)
                x += d.textlength(ch, font=small) * 1.6                     # set wide
            x = W * 0.075
            for ch in self.year[:ny]:
                d.text((x, H * 0.76), ch, font=big, fill=255)
                x += d.textlength(ch, font=big) * 1.45
            L = np.asarray(im, np.float32)[..., None] / 255
            shade = np.clip(cv2.GaussianBlur((L[..., 0] > 0).astype(np.float32), (0, 0), 16)[..., None] * 3, 0, 1)
            self.cache[(nw, ny)] = (L, shade)
        L, shade = self.cache[(nw, ny)]
        return img * (1 - 0.4 * shade) * (1 - L) + 0.92 * L


class Surveillance:
    """An outside camera's picture: cold, fine scan lines, thin boxes on faces, plain mono type (see the module doc)."""

    def __init__(self, plans):
        from filmkit import faces
        self.plans = plans
        self.app = faces.load(["detection", "recognition"], det_size=(1280, 1280), det_thresh=0.35)
        self.app640 = None
        self.target = {}
        for sid, p in plans.items():
            if p.get("ref"):
                ref = cv2.imread(str(config.get().at_root(p["ref"])))
                found = self.app.get(ref) if ref is not None else []
                if found:
                    self.target[sid] = max(found, key=lambda f: f.bbox[2] - f.bbox[0]).normed_embedding
                else:
                    print(f"WARNING: no face in the reference of {sid} ({p['ref']}): the first face is followed")
        self.font, self.small = mono(15), mono(11)
        self.box, self.track, self.front = {}, {}, {}

    def small_faces(self, img):
        """A face filling most of the frame is found at the lower detection size."""
        if self.app640 is None:
            from filmkit import faces
            self.app640 = faces.load(["detection"], det_size=(640, 640))
        return self.app640.get(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    def faces(self, img):
        return self.app.get(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    @staticmethod
    def snap(d, b, k, grow=(1.35, 1.45)):
        """b = (x0, y0, x1, y1); k = frames since it appeared: it closes in from 1.5x over 3 frames."""
        x0, y0, x1, y1 = b
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * grow[0], (y1 - y0) * grow[1]
        z = 1 + 0.5 * max(0, 2 - k) / 2
        d.rectangle([cx - w * z / 2, cy - h * z / 2, cx + w * z / 2, cy + h * z / 2], outline=INK, width=1)
        return cx - w / 2, cy + h / 2

    def apart(self, d, xy, text, k, rng):
        """The letters come apart: each drifts and drops out, k from 0 to 1."""
        x, y = xy
        for n, ch in enumerate(text):
            if rng.random() < k * 0.9:
                continue
            d.text((x + n * 8 + rng.normal(0, 14 * k), y + rng.normal(0, 9 * k)), ch, fill=INK, font=self.font)

    def follow(self, key, found, near):
        if not found:
            return self.track.get(key)
        c = np.array(near)
        f = min(found, key=lambda q: np.linalg.norm((q.bbox[:2] + q.bbox[2:]) / 2 - c))
        if np.linalg.norm((f.bbox[:2] + f.bbox[2:]) / 2 - c) < 60:
            self.track[key] = f.bbox.copy()
        return self.track.get(key)

    def frame(self, sid, img, fs, n_frames):
        p = self.plans[sid]
        mode = p.get("mode", "lock")
        design = int(p.get("design_frames", 0) or 0)
        if mode == "search" and design and n_frames < design:
            fs = int(round(fs * design / max(n_frames, 1)))          # the same events, in the time there is
        rng = np.random.default_rng(fs * 7 + 1)
        fade = float(np.clip((fs - 44) / 14, 0, 1)) if mode == "search" else 0.0
        out = img * (COLD * (1 - fade) + fade)
        out[::2] *= 0.86 + 0.14 * fade
        im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
        bare = np.asarray(im, np.float32) / 255                     # their picture before anything is drawn on it
        d = ImageDraw.Draw(im)
        if mode == "lock":
            lines = (list(p.get("lines") or []) + ["", "", ""])[:3]
            if self.box.get(sid) is None and fs >= 3:              # after a signal tear: a torn frame has no face
                fc = self.faces(img) or self.small_faces(img)
                self.box[sid] = max(fc, key=lambda q: q.bbox[2] - q.bbox[0]).bbox.copy() if fc else None
            if self.box.get(sid) is not None:
                bx = self.box[sid]
                self.snap(d, bx, fs - 3, grow=(1.04, 1.0))
                n = max(0, (fs - 5) * 2)                              # the type, left of the box at eye level
                xr, ym = bx[0] - 18, bx[1] + (bx[3] - bx[1]) * 0.38
                for k, (txt, m) in enumerate(((lines[0], n), (lines[1], n - len(lines[0])))):
                    t = txt[:max(0, m)]
                    if t:
                        d.text((xr - d.textlength(txt, font=self.font), ym + 20 * k), t, fill=INK, font=self.font)
            if lines[2] and fs >= 14 and (fs // 6) % 2 == 0:
                d.text((24, 22), lines[2], fill=INK, font=self.font)
        elif fs < 46:
            given = list(p.get("lines") or [])
            lines = given + ["MATCH 99%", "IDENTITY NOT FOUND", "MATCH 97%", "NOT FOUND"][len(given):]
            fc = self.faces(img)
            tk, nk = f"{sid}:target", f"{sid}:next"
            if fs == 0 or tk not in self.track:
                if fc:
                    want = self.target.get(sid)
                    w = (max(fc, key=lambda q: float(np.dot(q.normed_embedding, want))) if want is not None
                         else max(fc, key=lambda q: q.bbox[2] - q.bbox[0]))
                    self.track[tk] = w.bbox.copy()
            wb = self.follow(tk, fc, (self.track[tk][:2] + self.track[tk][2:]) / 2) if tk in self.track else None
            if wb is not None and 3 <= fs < 30:
                x, y = self.snap(d, wb, fs - 3)
                if fs < 16:
                    d.text((x, y + 6), lines[0][:max(0, (fs - 4) * 3)], fill=INK, font=self.font)
                elif fs < 22:
                    self.apart(d, (x, y + 6), lines[0], (fs - 16) / 6, rng)
                elif (fs // 2) % 2 == 0:
                    d.text((x, y + 6), lines[1], fill=INK, font=self.font)
            if wb is not None and 24 <= fs < 36:                    # the face next to them
                wc = (wb[:2] + wb[2:]) / 2
                if nk not in self.track:
                    others = [q for q in fc if np.linalg.norm((q.bbox[:2] + q.bbox[2:]) / 2 - wc) > 20]
                    if others:
                        self.track[nk] = min(
                            others, key=lambda q: np.linalg.norm((q.bbox[:2] + q.bbox[2:]) / 2 - wc)).bbox.copy()
                nb = self.follow(nk, fc, (self.track[nk][:2] + self.track[nk][2:]) / 2) if nk in self.track else None
                if nb is not None:
                    x, y = self.snap(d, nb, fs - 24)
                    d.text((x, y + 6), lines[2] if fs < 29 else lines[1], fill=INK, font=self.font)
            if 32 <= fs < 46:                                        # every face
                for q in fc:
                    if (fs + int(q.bbox[0])) % 5 == 0 and fs > 40:
                        continue                                    # they flicker out
                    x, y = self.snap(d, q.bbox, fs - 32)
                    d.text((x, y + 3), lines[3], fill=INK, font=self.small)
        res = np.asarray(im, np.float32) / 255
        if p.get("front_matte"):
            a = self.in_front(sid, p, fs, img)
            if a is not None:
                res = res * (1 - a[..., None]) + bare * a[..., None]   # the figure stays in front of the box
        return res

    def in_front(self, sid, p, fs, img):
        """The matte of a figure standing in front of the screen, for this frame, full size (white = them), or None.
        Only what is dark counts: a black figure on a lit wall."""
        if sid not in self.front:
            self.front[sid] = []
            cap = cv2.VideoCapture(str(config.get().at_root(p["front_matte"])))
            while True:
                ok, m = cap.read()
                if not ok:
                    break
                self.front[sid].append(m[..., 0].astype(np.float32) / 255)
            cap.release()
            if not self.front[sid]:
                print(f"WARNING: no front matte for {sid} ({p['front_matte']}): the box is drawn over the figure")
        mats = self.front[sid]
        if fs >= len(mats):
            return None
        m = mats[fs]
        a = np.zeros(img.shape[:2], np.float32)
        x0, y0 = p.get("front_at", [0, 0])
        h = min(m.shape[0], a.shape[0] - y0)
        w = min(m.shape[1], a.shape[1] - x0)
        a[y0:y0 + h, x0:x0 + w] = m[:h, :w]
        a *= np.clip((0.16 - img.mean(axis=2)) / 0.08, 0, 1)
        return cv2.GaussianBlur(cv2.dilate(a, np.ones((3, 3), np.uint8)), (0, 0), 0.8)


def drawn_shots(plan=None):
    """Shots whose look is drawn onto the finished film here (their clips in cut/ do not have it)."""
    plan = config.film("fx") if plan is None else plan
    out = set(plan.get("surveillance", {}))
    if (plan.get("super") or {}).get("shot"):
        out.add(plan["super"]["shot"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", help="the assembled cut (default cut/<board>_cut.mp4)")
    ap.add_argument("--out", help="default cut/<board>_fx.mp4")
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", dest="t1", type=float, default=None)
    ap.add_argument("--bars", action="store_true", help="a 2.39:1 letterbox")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    plan = config.film("fx")
    W, H = plan.get("size") or config.film("cut").get("size") or [1280, 720]
    FPS = cfg.fps
    bar_h = round((H - W / 2.39) / 2)
    src = a.src or str(cfg.cut / f"{cfg.board}_cut.mp4")
    out_path = a.out or str(cfg.cut / f"{cfg.board}_fx.mp4")
    board = boardio.read()
    shots = board["shots"]
    if a.t1 is None:
        a.t1 = shots[-1]["song_out"]
    bpm = float((board.get("audio") or {}).get("bpm") or 0)
    beat = float(plan.get("beat") or (60 / bpm if bpm else 0.5))
    start = [round(s["song_in"] * FPS) for s in shots]
    band = cfg.stems / "no_vocals.wav"
    pump = plan.get("pump", {})
    levels, rides = pump.get("sections", {}), pump.get("ride", {})
    kk = kicks(band, 0, float(pump.get("until") or shots[-1]["song_out"])) if levels else []
    ride = {sec: bass(band, float(t0), float(t1)) + (float(t0),) for sec, (t0, t1) in rides.items()}
    no_pump, pump_fade = set(pump.get("off", [])), set(pump.get("fade_out", []))
    hue = float(pump.get("hue", 30))
    punch = set(plan.get("punch", []))
    tear_in = {k: (v if isinstance(v, dict) else {"frames": v}) for k, v in plan.get("tear_in", {}).items()}
    dissolve_in, burn_in = plan.get("dissolve_in", {}), plan.get("burn_in", {})
    glitches = plan.get("glitch", [])
    collapse_out, fade_up, lid_out = plan.get("collapse_out", {}), plan.get("fade_up", {}), plan.get("lid_out", {})
    to_black, blacks = plan.get("to_black", {}), plan.get("black", [])
    sup = plan.get("super") or {}
    super_fx = Super(sup, FPS * beat, (W, H)) if sup.get("shot") else None
    bars = plan.get("bars", {})
    bars_skip = set(bars.get("skip", [])) | {s["id"] for s in shots if s.get("kind") == boardio.MADE_IN_EDIT}
    bars_open = bars.get("open") or {}
    their = Surveillance(plan["surveillance"]) if plan.get("surveillance") else None
    n0, n1 = round(a.t0 * FPS), round(a.t1 * FPS)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(a.t0), "-i", src, "-t", str(a.t1 - a.t0),
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-ss", str(a.t0), "-t", str(a.t1 - a.t0), "-i", str(cfg.song),
                            "-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p", "-af", "apad",
                            "-c:a", "aac", "-b:a", "256k", "-shortest", out_path], stdin=subprocess.PIPE)
    last_of = {}                 # the last frame of each shot, for transitions into the next
    prev_img = None
    for f in range(n0, n1):
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).astype(np.float32) / 255
        t = f / FPS
        i = max(k for k, st in enumerate(start) if st <= f)
        s = shots[i]
        sid, fs = s["id"], f - start[i]
        length = (start[i + 1] - start[i]) if i + 1 < len(shots) else round(s["song_out"] * FPS) - start[i]
        to_end = (start[i + 1] - f) if i + 1 < len(shots) else 999
        prev = shots[i - 1]["id"] if i else None
        rng = np.random.default_rng(1000 + f)
        if fs == 0 and prev_img is not None and prev:
            last_of[prev] = prev_img
        pv = last_of.get(prev)
        # ---- an outside camera's picture
        if their and sid in their.plans:
            img = their.frame(sid, img, fs, length)
        # ---- the pump
        lvl = 0.0 if sid in no_pump else float(levels.get(s.get("section"), 0.0))
        if sid in pump_fade:
            lvl *= max(0.0, 1 - fs / max(1, length))
        if lvl:
            if s.get("section") in ride:
                r, dt, r0 = ride[s["section"]]
                p = float(r[min(len(r) - 1, max(0, int((t - r0) / dt)))]) ** 1.6
            else:
                p = decay(t, kk, 0.15)
            if p > 0.02:
                g, _ = warm_glow(img, hue)
                img = np.clip(img * (1 - 0.13 * lvl * p) + g * (1.15 * lvl * p), 0, 1)
        # ---- blacks
        if sid in fade_up:
            img = img * min(1.0, (fs + 1) / max(1.0, FPS * float(fade_up[sid])))
        if super_fx and sid == sup["shot"]:
            img = super_fx(img, fs)
        if sid in lid_out and to_end <= int(lid_out[sid]):
            n = int(lid_out[sid])
            img[:round(H * (n + 1 - to_end) / n)] = 0
        if sid in to_black:
            tb = to_black[sid]
            k = np.clip((fs - float(tb.get("from", 0))) / max(1, float(tb.get("frames", 3))), 0, 1)
            img = img * (1 - k)
        for b in blacks:
            if b.get("shot") == sid and (("until" in b and t < float(b["until"])) or
                                         ("from" in b and t >= float(b["from"]))):
                img = img * 0
        # ---- transitions in
        if sid in burn_in and fs < int(burn_in[sid]) and pv is not None:
            _, m = warm_glow(img, hue)
            k = (fs + 1) / (int(burn_in[sid]) + 1)
            al = np.clip(k * 2 - (1 - np.clip(cv2.GaussianBlur(m, (0, 0), 9) * 3, 0, 1)), 0, 1)[..., None]
            img = pv * (1 - al) + img * al
        if sid in tear_in and fs < int(tear_in[sid]["frames"]) and pv is not None:
            n = int(tear_in[sid]["frames"])
            img = signal_tear(pv, img, (fs + 1) / (n + 1), rng, weak=float(tear_in[sid].get("weak", 1.0)))
        if sid in dissolve_in and fs < int(dissolve_in[sid]) and pv is not None:
            k = (fs + 1) / (int(dissolve_in[sid]) + 1)
            img = pv * (1 - k) + img * k
        if sid in punch and fs < 3:
            img = fringe(img, (18, 9, 3)[fs])
        for gl in glitches:
            if gl.get("shot") != sid:
                continue
            ft = f - round(float(gl["at"]) * FPS) if "at" in gl else fs
            if 0 <= ft < 4:
                img = tear(img, (1.0, 0.6, 0.3, 0.12)[ft], rng)
        if sid in collapse_out and to_end <= int(collapse_out[sid]):
            n = int(collapse_out[sid])
            img = collapse(img, 1 - (to_end - 1) / n)
        if a.bars and sid not in bars_skip:
            hb = bar_h
            if bars_open.get("shot") == sid:                  # the frame opens over the shot's first seconds
                u = float(np.clip(fs / (FPS * float(bars_open.get("seconds", 1.765))), 0, 1))
                hb = round(bar_h * (1 - u * u * (3 - 2 * u)))
            if hb:
                img[:hb] = 0
                img[H - hb:] = 0
        prev_img = img
        enc.stdin.write((np.clip(img, 0, 1) * 255).astype(np.uint8).tobytes())
        if f % 480 == 0:
            print(f"{t:6.1f}s {sid}", flush=True)
    enc.stdin.close()
    enc.wait()
    dec.wait()
    print(out_path)


if __name__ == "__main__":
    main()
