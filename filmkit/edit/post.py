"""Shots that are made in the edit, not shot: written as clips at the shot's exact frame count, timed to the song,
into cut/post/<ID>.mp4. edit/cut.py plays a clip there in place of the shot's take.

  python -m filmkit.edit.post [ID,ID,...]          (default: every shot in film.json "post")

Each shot is one entry of film.json "post", keyed by shot id; its span in the song is the board's song_in/song_out.
Text is never in the code: titles and credits come from the entry (default: none). Kinds:

  "title"   a picture (a take from its "start", or a still; cover-cropped; none = black) pushes in slowly ("push"
            about the point "at"); its bright parts bloom on the shot's first frames and settle (a hit, not a flash
            of the whole frame); the "lines" type on over it on a soft shade so they read on any picture; a tear
            crosses it at each song second in "tear_at" (a snare).
            A title that spends its shot arriving is not read: make the first line whole in about half a second
            ("whole_in") and the second on by the third beat, so both hold for two seconds or more.
  "black"   black (a real gap in the track).
  "card"    the end card on black: "lines" type on as in a title, then "credit" (a list of lines, typed a letter
            every "credit_per" seconds from "credit_at"); everything holds and fades out over the last "fade" seconds.
            An emoji in a credit is drawn in its own colours when an emoji font is found.
  "spread"  lights that spread across a dark city seen from high up, over a locked-off take of it ("take": a name in
            takes/extra/, the newest <name>_s*.mp4, read from "from" seconds). On each song second in "seeds" one
            window lights and swells once; from "spread_at" every lit house throws a hair-thin thread of light to two
            to four houses near it on each 16th note (a few leap far), a short light running along each thread, until
            a thousand are lit. Houses are placed where the take has fine detail (roofs, windows, streets; not water
            or haze), sparser toward the top (further away). The view pulls back from "zoom"[0] to "zoom"[1] over the
            run, centred on the first window. One entry can span a run of shots ("shots": [ID, ID]): it is rendered
            as one continuous shot and cut where the board cuts. The model is never asked to light a window: that is
            drawn here, so it lands on the word.

Entry fields (all optional except "kind"):
  title:  {"kind": "title", "picture": "<path from the root: .mp4 or still>", "start": 0.0, "push": 1.06,
           "at": [0.5, 0.5], "title_y": 360, "bloom": true, "tear_at": [20.3],
           "lines": [{"text": "A TITLE", "size": 42, "dy": -36, "at": 0.05, "whole_in": 0.5},
                     {"text": "an artist", "size": 28, "dy": 22, "at_beats": 2, "per": 0.02}]}
  card:   {"kind": "card", "lines": [...as above, "dy" from the middle], "credit": ["line one", "line two"],
           "credit_at": 1.3, "credit_per": 0.014, "credit_size": 25, "credit_dy": 44, "fade": 0.7}
  spread: {"kind": "spread", "shots": [ID, ID], "take": "<extra take name>", "from": 0.8,
           "seeds": [[x, y, song second], [x, y, song second]], "spread_at": <song second>, "zoom": [1.58, 1.30],
           "gain": 1.7, "houses": 1150, "colour": [255, 153, 41]}       (seed x, y in the take's pixels; colour RGB)
The beat is the board's audio.bpm (or film.json "post_beat" seconds); a 16th is a quarter of it.
"""
import argparse
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from filmkit import boardio, config
from filmkit.edit.fx import mono

W, H = 1280, 720


def fps():
    return config.get().fps


def nframes(a, b):
    return round(b * fps()) - round(a * fps())


def write(sid, frames):
    out = config.get().post
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r",
                          str(fps()), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                          str(out / f"{sid}.mp4")], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    print(sid, "->", out / f"{sid}.mp4")


def text_layer(lines):
    """lines: [(text, size, y, n_chars_shown)] -> float image 0..1 (white type, centred)."""
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for text, size, y, n in lines:
        f = mono(size)
        full_w = d.textlength(text, font=f)
        d.text(((W - full_w) / 2, y), text[:n], font=f, fill=255)
    return np.asarray(im, np.float32) / 255


def tear(img, rng, strength=1.0):
    out = img.copy()
    y = 0
    while y < H:
        h = int(rng.integers(6, 40))
        dx = int(rng.normal(0, 22 * strength)) if rng.random() < 0.45 else 0
        out[y:y + h] = np.roll(img[y:y + h], dx, axis=1)
        y += h
    b, g, r = cv2.split(out)
    return cv2.merge([np.roll(b, -4, 1), g, np.roll(r, 4, 1)])


def typed(t, t0, text, per):
    return 0 if t < t0 else min(len(text), int((t - t0) / per) + 1)


def typed_lines(spec_lines, t, a, y0, beat):
    """The title lines of an entry at song time t (shot starts at a), as text_layer input."""
    out = []
    for ln in spec_lines:
        text = ln.get("text", "")
        if not text:
            continue
        at = a + float(ln.get("at", 0.0)) + float(ln.get("at_beats", 0)) * beat
        per = float(ln["whole_in"]) / len(text) if ln.get("whole_in") else float(ln.get("per", 0.03))
        out.append((text, int(ln.get("size", 32)), y0 + float(ln.get("dy", 0)), typed(t, at, text, per)))
    return out


def cover(img):
    ih, iw = img.shape[:2]
    k = max(W / iw, H / ih)
    img = cv2.resize(img, (round(iw * k), round(ih * k)), interpolation=cv2.INTER_AREA)
    y, x = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y:y + H, x:x + W].astype(np.float32)


def background(spec, n):
    """A title's picture, n frames: a take (from its start) or a still, cover-cropped to the frame. None for black."""
    src = spec.get("picture", "")
    if not src:
        return None
    path = config.get().at_root(src)
    if src.lower().endswith((".mp4", ".mov", ".webm")):
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_MSEC, float(spec.get("start", 0.0)) * 1000)
        out = []
        while len(out) < n:
            ok, f = cap.read()
            if not ok:
                break
            out.append(cover(f))
        cap.release()
        if not out:
            raise SystemExit(f"cannot read {path}")
        return out + [out[-1]] * (n - len(out))
    im = cv2.imread(str(path))
    if im is None:
        raise SystemExit(f"cannot read {path}")
    return [cover(im)] * n


def push(img, k, at):
    """Scale about the point `at` (fractions of the frame) by k >= 1."""
    cx, cy = at[0] * W, at[1] * H
    M = np.float32([[k, 0, cx * (1 - k)], [0, k, cy * (1 - k)]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def title(sid, spec, span, beat):
    a, b = span
    rng = np.random.default_rng(3)
    n = nframes(a, b)
    bg = background(spec, n)
    ty = float(spec.get("title_y", H / 2))
    tears = [float(x) for x in spec.get("tear_at", [])]
    frames = []
    for i in range(n):
        t = a + i / fps()
        L = text_layer(typed_lines(spec.get("lines", []), t, a, ty, beat))
        if bg is None:
            f = np.repeat(L[..., None] * 235, 3, 2)
        else:
            img = push(bg[i], 1 + (float(spec.get("push", 1.06)) - 1) * i / max(1, n - 1), spec.get("at", (0.5, 0.5)))
            if spec.get("bloom", True):              # the hit: the bright parts bloom and settle, no flash
                k = np.exp(-i / 4.0)
                lum = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
                hi = np.clip((lum - 0.55) / 0.45, 0, 1)[..., None]
                bloom = cv2.GaussianBlur(img * hi, (0, 0), 18)
                img = img * (1 + 0.35 * k * hi) + bloom * (0.25 + 0.9 * k)
            shade = cv2.GaussianBlur((L > 0).astype(np.float32), (0, 0), 14)[..., None]
            img = img * (1 - 0.45 * np.clip(shade * 3, 0, 1))      # a soft shade so the type reads on any picture
            f = img * (1 - L[..., None]) + 235 * L[..., None]
        if any(tt <= t < tt + 2 / fps() for tt in tears):
            f = tear(f, rng)
        frames.append(f)
    write(sid, frames)


def emoji_font(size):
    for name in ("seguiemj.ttf", "NotoColorEmoji.ttf", "Apple Color Emoji.ttc"):
        for d in ("", "C:/Windows/Fonts/", "/usr/share/fonts/truetype/noto/", "/System/Library/Fonts/"):
            try:
                return ImageFont.truetype(d + name, size)
            except OSError:
                pass
    return None


def credit_layer(lines, n_chars, size, y0, gap):
    """The credit, its first n_chars typed, centred, white mono; an emoji in its own colours. -> BGR float 0..255."""
    im = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    font, emo = mono(size), emoji_font(size)

    def is_emoji(ch):
        return emo is not None and ord(ch) > 0xFFFF

    def width(ch):
        return d.textlength(ch, font=emo if is_emoji(ch) else font)
    left = n_chars
    for k, line in enumerate(lines):
        x = (W - sum(width(c) for c in line)) / 2
        for ch in line[:max(0, left)]:
            if is_emoji(ch):
                d.text((x, y0 + k * gap - size * 0.08), ch, font=emo, embedded_color=True)
            else:
                d.text((x, y0 + k * gap), ch, font=font, fill=(235, 235, 235))
            x += width(ch)
        left -= len(line)
    return np.asarray(im, np.float32)[..., ::-1]


def card(sid, spec, span, beat):
    """The end card: black; the title lines type on, then the credit under them; all hold, then fade out."""
    a, b = span
    lines = spec.get("credit", [])
    total = sum(len(x) for x in lines)
    at, per = float(spec.get("credit_at", 1.3)), float(spec.get("credit_per", 0.014))
    size, dy, fade = int(spec.get("credit_size", 25)), float(spec.get("credit_dy", 44)), float(spec.get("fade", 0.7))
    frames = []
    for i in range(nframes(a, b)):
        t = a + i / fps()
        L = text_layer(typed_lines(spec.get("lines", []), t, a, H / 2, beat))
        n = 0 if t < a + at else min(total, int((t - a - at) / per) + 1)
        k = min(1.0, max(0.0, (b - t) / fade)) if fade else 1.0
        frames.append((np.repeat(L[..., None] * 235, 3, 2) + credit_layer(lines, n, size, H / 2 + dy, 40)) * k)
    write(sid, frames)


def black(sid, spec, span, beat):
    write(sid, [np.zeros((H, W, 3), np.float32)] * nframes(*span))


def swell(t, at, dur=0.32):
    if t < at:
        return 0.0
    u = (t - at) / dur
    return 1.0 + 0.9 * np.exp(-3 * u) * np.sin(min(u, 1) * np.pi) if u < 3 else 1.0


def spread(ids, spec, spans, beat):
    """All frames of a run of shots as one continuous shot (the cuts between them are only lines on the board)."""
    cfg = config.get()
    a, b = spans[0][0], spans[-1][1]
    n = nframes(a, b)
    sixteenth = beat / 4
    colour = np.array(spec.get("colour", [255, 153, 41]), np.float32)[::-1] / 255      # BGR, 0..1
    found = sorted(cfg.extra_takes.glob(spec["take"] + "_s*.mp4"), key=lambda q: q.stat().st_mtime)
    if not found:
        raise SystemExit(f"no take {spec['take']}_s*.mp4 in {cfg.extra_takes}")
    take = found[-1]
    cap = cv2.VideoCapture(str(take))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(float(spec.get("from", 0.8)) * fps()))   # its first moments are waking up
    src = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok and not src:
            raise SystemExit(f"cannot read {take}")
        src.append(f if ok else src[-1])
    cap.release()
    th, tw = src[0].shape[:2]
    gray = cv2.cvtColor(np.median(np.stack(src[::8]), 0).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # where the houses are: fine detail (roofs, windows, streets); water and a sky of haze have none
    det = cv2.GaussianBlur(np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2.5)), (0, 0), 5)
    wgt = np.clip((det - np.percentile(det, 35)) / (np.percentile(det, 92) - np.percentile(det, 35) + 1e-6), 0, 1)
    rng = np.random.default_rng(11)

    def depth(y):
        return 0.5 + 0.5 * (y / th)                     # the top of the picture is further away
    seeds = spec["seeds"]
    pts = [(float(x), float(y)) for x, y, _ in seeds]
    tries = 0
    while len(pts) < int(spec.get("houses", 1150)) and tries < 400000:
        tries += 1
        x, y = rng.uniform(4, tw - 4), rng.uniform(4, th - 4)
        if rng.random() > wgt[int(y), int(x)]:
            continue
        d = np.hypot(np.array(pts)[:, 0] - x, np.array(pts)[:, 1] - y).min()
        if d > 5 + 9 * depth(y) ** 2:
            pts.append((x, y))
    P = np.array(pts, np.float32)
    # every 16th note each house that has it gives it to two to four houses near it; a few threads leap far
    reached = {k: (float(seeds[k][2]), None) for k in range(len(seeds))}
    live = list(range(len(seeds)))
    t_gen = float(spec.get("spread_at", spans[min(1, len(spans) - 1)][0])) + 0.03
    while t_gen < b - 0.05 and len(reached) < len(P):
        new = []
        free = np.array([k for k in range(len(P)) if k not in reached])
        for k in live:
            if not len(free):
                break
            dist = np.hypot(P[free, 0] - P[k, 0], P[free, 1] - P[k, 1])
            R = 150 * depth(P[k, 1])
            near = free[(dist > 0.15 * R) & (dist < R)]
            want = int(rng.choice([2, 3, 3, 4]))
            pick = list(rng.choice(near, size=min(want, len(near)), replace=False)) if len(near) else []
            if rng.random() < 0.12:
                far = free[(dist > R) & (dist < 420)]
                if len(far):
                    pick.append(int(rng.choice(far)))
            for j in pick:
                j = int(j)
                if j not in reached:
                    reached[j] = (t_gen + rng.uniform(0.02, sixteenth), k)
                    new.append(j)
            free = np.array([q for q in free if q not in reached])
        live = new or live
        t_gen += sixteenth
    z0, z1 = spec.get("zoom", [1.58, 1.30])
    gain = float(spec.get("gain", 1.7))
    trail = 0.09
    frames = []
    for i in range(n):
        t = a + i / fps()
        u = i / max(1, n - 1)
        z = z0 + (z1 - z0) * (u * u * (3 - 2 * u))
        cx = float(np.clip(P[0][0], W / 2 / z, tw - W / 2 / z))   # the first window is the centre for as long as the
        cy = float(np.clip(P[0][1], H / 2 / z, th - H / 2 / z))   # take has picture round it, then it slides
        M = np.float32([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]])
        base = cv2.warpAffine(src[i], M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        base = np.clip(base.astype(np.float32) * gain, 0, 255) * min(1.0, (i + 1) / 8) ** 1.5   # up out of the black
        c = np.zeros((th * 2, tw * 2, 3), np.float32)                        # the drawing, twice the take's size
        for k, (tr, par) in reached.items():
            x, y = P[k] * 2
            d = depth(P[k, 1])
            if par is None:
                sw = swell(t, tr)
                if sw:                                          # a window: small, hot; the glow does the rest
                    cv2.circle(c, (int(x), int(y)), 3, tuple(float(v * 330 * min(1, (t - tr) * 12) * sw)
                                                             for v in colour), -1, cv2.LINE_AA)
                elif k == 0:                                                 # before it: a faint white ember
                    e = max(0.0, 1 - i / 6)
                    col = np.array([1.0, 1.0, 1.0]) * e + colour * (1 - e)
                    cv2.circle(c, (int(x), int(y)), 3, tuple(float(v * (110 + 145 * e)) for v in col), -1, cv2.LINE_AA)
                continue
            start = tr - trail
            if t < start:
                continue
            px, py = P[par] * 2
            w = min(1.0, (t - start) / trail)
            ex, ey = px + (x - px) * w, py + (y - py) * w
            cv2.line(c, (int(px), int(py)), (int(ex), int(ey)), tuple(float(v * 62 * d) for v in colour), 1,
                     cv2.LINE_AA)
            if w < 1:                                                        # the light running along the thread
                hx, hy = px + (x - px) * max(0, w - 0.14), py + (y - py) * max(0, w - 0.14)
                cv2.line(c, (int(hx), int(hy)), (int(ex), int(ey)), tuple(float(v * 255) for v in colour), 1,
                         cv2.LINE_AA)
            else:
                cv2.circle(c, (int(x), int(y)), 3 if d > 0.78 else 2,
                           tuple(float(v * 255 * (0.75 + 0.25 * d)) for v in colour), -1, cv2.LINE_AA)
        M2 = np.float32([[z / 2, 0, M[0, 2]], [0, z / 2, M[1, 2]]])
        ov = cv2.warpAffine(c, M2, (W, H), flags=cv2.INTER_AREA)
        lum = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        lum = lum.astype(np.float32)[..., None] / 255
        g1, g2 = cv2.GaussianBlur(ov, (0, 0), 1.6), cv2.GaussianBlur(ov, (0, 0), 9.0)
        frames.append(base + ov * 1.4 + g1 * 1.6 + g2 * 2.4 * (0.35 + 2.2 * lum))   # the wide glow falls ON the roofs
    print(f"spread: {take.name}, {len(P)} houses, {len(reached)} reached by {b:.2f}")
    k = 0
    for sid, (s0, s1) in zip(ids, spans):
        m = nframes(s0, s1)
        write(sid, frames[k:k + m])
        k += m


KINDS = {"title": title, "card": card, "black": black}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="?", default="", help="shot ids (default: every entry of film.json post)")
    ap.add_argument("--size", default="1280x720", help="the film's frame size")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    global W, H
    W, H = (int(v) for v in a.size.split("x"))
    plan = config.film("post")
    board = boardio.read()
    shots = boardio.by_id(board)
    bpm = float((board.get("audio") or {}).get("bpm") or 0)
    beat = float(config.film().get("post_beat") or (60 / bpm if bpm else 0.5))
    want = boardio.ids(a.ids) or list(plan)
    done = set()
    for sid in want:
        spec = plan.get(sid)
        if spec is None:
            owner = next((k for k, v in plan.items() if sid in v.get("shots", [])), None)
            if owner is None:
                raise SystemExit(f"{sid}: not in film.json post ({cfg.film_file})")
            sid, spec = owner, plan[owner]
        if sid in done:
            continue
        done.add(sid)
        kind = spec.get("kind", "title")
        if kind == "spread":
            ids = spec.get("shots") or [sid]
            spread(ids, spec, [boardio.span(shots[x]) for x in ids], beat)
            done.update(ids)
        elif kind in KINDS:
            KINDS[kind](sid, spec, boardio.span(shots[sid]), beat)
        else:
            raise SystemExit(f"{sid}: unknown kind {kind!r} (title, card, black, spread)")


if __name__ == "__main__":
    main()
