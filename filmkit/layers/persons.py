"""A shot with several people in it: one take per person, cut out and stacked.

For multiple-person shots every person's action is generated as its own layer and the layers are stacked; otherwise
the shot looks bad. From one frame with everyone in it the video model moves one person and leaves the rest standing
(a hand-over in a room of five: only the two in front moved), or moves them all as one thing (three people shouting:
three mouths, one movement). So every person - or every pair that touches, like a hand-over - gets a frame that holds
only them (the shot's frame with the others painted out: GPT image through frames/codex_image.py), a take of their own
from it with their own action, and a cut-out (BiRefNet, matte.py). The layers are stacked back to front. The first
layer of a shot is its base: it is used whole (its own room is the shot's room), the others are cut out and laid
over it.

  python -m filmkit.layers.persons frames <ID,ID>   paint each layer's frame, three at a time
                                                    -> shoot/persons/<ID>_<layer>.png (a frame that exists is kept;
                                                    each is lined up with the shot's frame)
  python -m filmkit.layers.persons jobs <ID,ID>     add the layers' takes to take_extra.json (takes/take.py renders
                                                    them: PL_<ID>_<layer>)
  python -m filmkit.layers.persons comp <ID,ID> [<layer>=<part of a take's name>] [<layer>@=<seconds>]
                                    [<layer>x=<speed>] [reopened=1] [plain=1] [nounify=1] [keepone=1] [sigmas=...]
                                                    trim, cut out, stack -> cut/post/<ID>.mp4; then board/boardsync.py
                                                    shows it
  python -m filmkit.layers.persons rain <ID,ID>     only the rain layer again (shots in rain_shots.json), after its
                                                    weight changed
  python -m filmkit.layers.persons pending <ID,ID>  how many layers have a frame and no take yet
  python -m filmkit.layers.persons state

comp, step by step: 1. every layer: its take, its liveliest stretch, its cut-out; 2. each layer takes the light it has
in the shot's own frame (a person painted alone is lit evenly to their edges); 3. stacked back to front, each
shading what is just behind it; 4. redrawn lightly as one photograph (unify.py), then the small faces laid back from
the stack (keepfaces.py); 5. rain, where the shot has it, as its own layer on top. comp options: plain=1 = no relight,
no shadow, no redraw (the stack as it comes); nounify=1 = no redraw; keepone=1 = the redraw from last time is used
again; sigmas=... = the redraw's strength.

Layers that speak or shout (key "lip") are rendered with the shot's voice through the lipsync workflow from their own
frame (takes/personlip.py); the others are movement takes. A picked shot is never rebuilt, unless a note of the
director's own reopened it: then `comp <ID> reopened=1` (the pick and the status stay theirs). Prompts that go to the
outside image service describe the picture only: no names, no title.

The shots: film.json "persons", and persons_more.json in the work folder (same schema; it wins on a clash):
  {"SHOT01": {"secs": 5.0,                 length of every layer's take (the shot plus room at both ends)
              "sigmas": "0.45,0.2,0.0",    optional: the one-photograph redraw's strength
              "faces_under": 120,          optional: faces narrower than this come back from the stack
              "layers": [ {layer}, ... ]}} back to front; the first is the base
A layer:
  name     a plain word for the person ("lead", "pair", "crowd"): file names use it
  keep     who stays in that layer's frame, described by how they look (never by name)
  gone     who is painted out;  behind  what is seen where they were
  beats    the layer's action for its take, timed from the first frame;  sound  its soundscape;  seed
  lip      "h3": a speaking layer, rendered by takes/personlip.py from the shot's voice
  at       second of the take the shot starts on (default: the liveliest stretch; a lip layer starts on the line)
  speed    played this much faster than the take;  freeze  hold the last frame when a take runs out (a palm over
           the lens);  mirror  flip left to right;  move  [dx, dy] px: slide a cut-out person to make room
  hold     false: no light hold (default true: H3 lifts dark frames as it goes)
  key      "green": the layer was painted and rendered over flat green and is keyed (a front row of dark,
           out-of-focus heads the cut-out model does not find); "diff": cut out by its difference from the take's own
           empty place (a person who walks through and out: the shadow they throw and the glow in their hand come too)
  zone     [x0, y0, x1, y1] (shares of the frame): keep the cut-out to this part of the frame
  also     [[x0, y0, x1, y1], ...]: parts of the frame cut out again by themselves and added (the model keeps the one
           figure it finds most striking: in an over-the-shoulder pair it dropped the head in the foreground)
  whole_from  second of the take from which the layer is used whole (a hand that has come up to the lens)
  blur     px: a front row out of focus (the take draws it sharp)
  relight  false: keep the layer's own light;  shade  false: this person throws no shadow forward (stands behind)
  tall     the centre (share of the frame's width) of an upright 9:16 strip the layer's take is made from, so a small
           face is drawn 1.8x bigger and laid back at size
A thin prop held in a hand is dropped by the cut-out model as soon as it darkens. So whoever HOLDS THE PROP is the
base, used whole, even when they stand in front; the person behind is cut out and laid over where the two do not
overlap, with "shade": false so that they throw no shadow forward.
"""
import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from filmkit import boardio, config
from filmkit.layers import rain
from filmkit.layers.common import FPS, SIZE, gpt_image
from filmkit.layers.common import frames as _frames, write as _write

DEFAULT_LORA = ["better_motion_h3_lora_v1_500.safetensors=0.5"]
ALONE = " The camera is locked off. Nobody else is in the picture and nobody else comes into it."
TALL = (704, 1248)   # a `tall` layer's take: an upright strip of the frame, so a small face is drawn 1.8x bigger
HEAD = 0.5           # a layer this lively from 0.6 s on is read from there
CAP = 0.9            # change a frame (320x180 grey) a single layer may average: more is one person leaning over another
ONE = ("One real photograph: the same light falls on everyone, and each person shades the one behind where they "
       "overlap. Small movements, each person in their own time. The light, the colours and the framing never change. "
       "The camera is locked off.")
SHADOW = 0.2         # how far a person in front darkens what is just behind their edge (follows them as they move)


def shots():
    """{shot id: {secs, layers, ...}}: film.json "persons", then persons_more.json in the work folder."""
    out = {k: v for k, v in config.film("persons").items() if not k.startswith("_")}
    more = config.get().work / "persons_more.json"
    if more.is_file():
        out.update({k: v for k, v in json.loads(more.read_text(encoding="utf-8")).items() if not k.startswith("_")})
    return out


def lora():
    return config.film("persons_lora", DEFAULT_LORA)


def out_dir():
    return config.get().shoot / "persons"


def work_dir():
    return config.get().cut / "layers"


def extra_dir():
    return config.get().extra_takes


def board_shot(sid):
    return boardio.shot(sid)


def frame_of(sid, layer):
    return out_dir() / f"{sid}_{layer['name']}.png"


def take_of(sid, layer):
    t = sorted(extra_dir().glob(f"PL_{sid}_{layer['name']}_*.mp4"), key=lambda p: p.stat().st_mtime)
    return t[-1] if t else None


def read(path, start=0, n=None, grey=False):
    return _frames(path, grey=grey, start=start, n=n, size=SIZE)


def write(path, fr):
    _write(path, fr, FPS)


def align(pic, ref):
    """Line a painted frame up with the shot's frame: the painter keeps the person but may slide or scale the whole
    picture a little, and a layer that starts 20 px off opens a seam where two people touch. Matches features over the
    whole picture (the room and the kept person are the same in both), fits shift + scale + turn, and warps the painted
    frame onto the shot's. Returns (picture, note)."""
    h, w = ref.shape[:2]
    pic = cv2.resize(pic, (w, h), interpolation=cv2.INTER_LANCZOS4)
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None:
        return pic, "no features: left as painted"
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.7 * n.distance]
    if len(good) < 40:
        return pic, f"only {len(good)} matches: left as painted"
    a = np.float32([k1[m.queryIdx].pt for m in good])
    b = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M is None or inl.sum() < 30:
        return pic, "no fit: left as painted"
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    dx = float(M[0, 2] + (M[0, 0] - 1) * w / 2 + M[0, 1] * h / 2)
    dy = float(M[1, 2] + M[1, 0] * w / 2 + (M[1, 1] - 1) * h / 2)
    note = f"{int(inl.sum())} matches, scale {scale:.3f}, shift {dx:+.1f},{dy:+.1f} px"
    if not 0.9 < scale < 1.1 or abs(dx) > 0.08 * w or abs(dy) > 0.08 * h:
        return pic, note + " - TOO FAR OFF, left as painted: look at it"
    if abs(scale - 1) < 0.002 and abs(dx) < 1 and abs(dy) < 1:
        return pic, note + " (in place)"
    pic = cv2.warpAffine(pic, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return pic, note + " (lined up)"


def paint(sid, layer, frame):
    out = frame_of(sid, layer)
    if out.is_file():
        return f"{out.name} kept"
    raw = out_dir() / f"{sid}_{layer['name']}_raw.png"
    what = (f"Edit reference image 1. Keep only {layer['keep']}, exactly as in the picture: the same face, hair, skin, "
            f"clothes, pose, size and place in the frame, in exactly the same light. Remove {layer['gone']} "
            f"completely. Where they were, show what is behind them: {layer['behind']}. Where they covered part of "
            f"someone who stays, complete that body and clothing naturally. Change nothing else: the same framing, "
            f"lens, depth of field, colours, darkness and film grain. Add nobody and nothing. Photoreal.")
    r = gpt_image(raw, what, [frame])
    if not raw.is_file():
        (out_dir() / f"{sid}_{layer['name']}.log").write_text((r.stdout or "")[-3000:] + (r.stderr or "")[-3000:],
                                                             encoding="utf-8")
        return f"{time.strftime('%H:%M:%S')} {out.name} FAILED"
    pic, note = align(cv2.imread(str(raw)), cv2.imread(str(frame)))
    cv2.imwrite(str(out), pic)
    return f"{time.strftime('%H:%M:%S')} {out.name}: {note}"


def column(layer):
    """Left and right edge (pixels of SIZE) of the upright strip a `tall` layer's take is made from. `tall` is the
    strip's centre as a share of the frame's width. In a wide shot a face 90 pixels across does not hold through a
    head turn (red lips, a plain grey crest of hair by 2.6 s); the same person filmed from a 9:16 strip that holds all
    of them is drawn 1.8 times bigger and laid back at size."""
    w = round(SIZE[1] * TALL[0] / TALL[1] / 2) * 2
    x0 = min(max(round(layer["tall"] * SIZE[0] - w / 2) // 2 * 2, 0), SIZE[0] - w)
    return x0, x0 + w


def strip_of(sid, layer):
    """The layer's frame cut down to its strip, at the frame's own sharpness: the start frame of a `tall` take."""
    out = out_dir() / f"{sid}_{layer['name']}_tall.png"
    pic = cv2.imread(str(frame_of(sid, layer)))
    x0, x1 = column(layer)
    k = pic.shape[1] / SIZE[0]
    cv2.imwrite(str(out), pic[:, round(x0 * k):round(x1 * k)])
    return out


def widen(tk, sid, layer):
    """A `tall` take put back where its strip was cut from, as a take of the whole frame. Round the strip is the
    layer's own still frame: only the cut-out of the person is used, so the join is never seen."""
    out = work_dir() / f"{tk.stem}_wide.mp4"
    if out.is_file():
        return out
    work_dir().mkdir(parents=True, exist_ok=True)
    x0, x1 = column(layer)
    base = cv2.resize(cv2.imread(str(frame_of(sid, layer))), SIZE, interpolation=cv2.INTER_AREA)
    fr = []
    for f in _frames(tk):
        c = base.copy()
        c[:, x0:x1] = cv2.resize(f, (x1 - x0, SIZE[1]), interpolation=cv2.INTER_AREA)
        fr.append(c)
    write(out, fr)
    return out


def do_frames(ids, par=3):
    cfg = config.get()
    table = shots()
    out_dir().mkdir(parents=True, exist_ok=True)
    jobs = [(sid, layer, cfg.at_root(board_shot(sid)["start_frame"])) for sid in ids for layer in table[sid]["layers"]]
    with ThreadPoolExecutor(par) as ex:
        for line in ex.map(lambda j: paint(*j), jobs):
            print(line, flush=True)
    print("frames done", time.strftime("%H:%M:%S"))


def do_jobs(ids):
    cfg = config.get()
    table = shots()
    f = cfg.work / "take_extra.json"
    ex = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []
    have = {j["name"] for j in ex}
    new = []
    for sid in ids:
        for layer in table[sid]["layers"]:
            name = f"PL_{sid}_{layer['name']}"
            if layer.get("lip") or name in have:
                continue
            if not frame_of(sid, layer).is_file():
                print(name, "has no frame yet")
                continue
            job = {"name": name, "seed": layer.get("seed", 7), "start": cfg.rel(frame_of(sid, layer)),
                   "secs": table[sid]["secs"], "loras": lora(), "sound": layer.get("sound", "The room."),
                   "beats": layer["beats"] + ALONE}
            if layer.get("tall") is not None:
                job.update(start=cfg.rel(strip_of(sid, layer)), size=list(TALL))
            new.append(job)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(ex + new, indent=1, ensure_ascii=False), encoding="utf-8")
    print("added", [j["name"] for j in new])


def soft(mattes):
    """The cut-out, treated as comp.py treats it: steadied over 3 frames, pulled in a pixel, softened."""
    a = np.stack(mattes).astype(np.float32) / 255.0
    a = (np.concatenate([a[:1], a[:-1]]) + a + np.concatenate([a[1:], a[-1:]])) / 3.0
    k = np.ones((3, 3), np.uint8)
    a = np.stack([cv2.GaussianBlur(cv2.erode(f, k), (0, 0), 1.1) for f in a])
    return np.clip((a - 0.06) / 0.88, 0, 1)


def green_key(fr):
    """Cut-out and clean picture of a layer filmed against flat green. The cut-out model finds one striking figure; a
    front row of dark, out-of-focus heads against a dark room it does not find at all (an empty cut-out, or the
    railing behind them). So such a layer is painted and rendered over green and keyed, the way a film would."""
    mats, out = [], []
    for f in fr:
        x = f.astype(np.float32) / 255.0
        b, g, r = x[..., 0], x[..., 1], x[..., 2]
        k = g - np.maximum(r, b)
        a = 1 - np.clip((k - 0.05) / 0.15, 0, 1)
        g2 = np.minimum(g, np.maximum(r, b) + 0.01)       # the green that spilled onto hair and shoulders
        mats.append(np.uint8(a * 255))
        out.append(np.uint8(np.clip(np.dstack([b, g2, r]) * 255, 0, 255)))
    return mats, out


def diff_key(tk, fr):
    """Cut-out of a layer by its difference from its own empty place: for a locked-off take in which the person walks
    through and out. The empty place is the take's median picture over its whole length (wherever someone only passes,
    the median is the place without them). What differs from it is the person AND what they do to the place: the
    shadow they throw on the wall, the glow of the screen in their hand. The cut-out model keeps only the body, and a
    walker laid on a wall without their shadow is the pasted look. Not for someone who stays put: they are in the
    median. Fence it with "zone": everything else that moves in the take differs too."""
    al = read(tk)
    bg = np.median(np.stack([cv2.resize(f, SIZE) for f in al[::3]]), axis=0).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.2)
    k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mats = []
    for f in fr:
        x = cv2.GaussianBlur(cv2.resize(f, SIZE).astype(np.float32), (0, 0), 1.2)
        g = float(np.median((x.sum(2) + 3) / (bg.sum(2) + 3)))         # the take's light drifts a little as it goes
        d = np.abs(x - bg * g).max(2)
        m = np.clip((d - 9) / 16, 0, 1)
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_OPEN, k3), k5)   # specks out, then a little wider than the change
        # A grey shirt on grey steps, a black coat on a dark stair, the bars of a banister in front of the walker:
        # there the difference is small and the body came out striped and half see-through (a ghost on the stairs).
        # So every patch of clear change is closed over its gaps and filled: the body is solid, its shadow stays soft.
        core = cv2.morphologyEx(np.uint8(d > 13), cv2.MORPH_CLOSE, kc)
        cn, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros_like(core)
        cv2.drawContours(solid, [c for c in cn if cv2.contourArea(c) >= 500], -1, 1, -1)
        mats.append(np.uint8(np.maximum(m, solid.astype(np.float32)) * 255))
    return mats


def liveliest(tk, n):
    """The second a take's liveliest stretch of n frames starts on. A person rendered alone sits nearly still for about
    two seconds and then reacts (0.2 of change a frame from 0.7 s, 0.7-2.0 from 2.4 s), so the head of the take is
    the dead part: the shot is read from where they move."""
    g = read(tk, grey=True)
    g = [cv2.resize(f, (320, 180)).astype(np.float32) for f in g]
    d = np.array([0.0] + [float(np.abs(g[i] - g[i - 1]).mean()) for i in range(1, len(g))])
    lo, hi = round(0.6 * FPS), len(g) - n - 3
    if hi <= lo:
        return 0.7, 0.0
    m = {k: float(d[k:k + n].mean()) for k in range(lo, hi + 1)}
    if m[lo] >= HEAD:                                    # already moving at the head: the action starts with the frame
        return lo / FPS, m[lo]                           # (people carrying boxes out from frame 0 were already small
    calm = [k for k in m if m[k] <= CAP]                 # at the far door when read from 2.3 s)
    best = max(calm, key=m.get) if calm else min(m, key=m.get)
    return best / FPS, m[best]


def relight(orig, first, valid):
    """What to multiply a layer by so it carries the light it has in the shot's own frame. A person painted alone is lit
    evenly to their edges; in the group frame the people in front shade them. Stacked as they come, the layers read as
    cut-outs. The ratio is taken soft (22 px), only where this layer is seen in the group frame, and carried outward
    from there (70 px, then one number)."""
    # Brightness only, the same for red, green and blue: taken per colour, a red rim light that the group frame shades
    # was turned green as a man walked through it. Shade darkens; it does not change the colour of the light.
    def grey(im):
        return np.repeat(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[..., None].astype(np.float32) + 3, 3, 2)
    v = valid[..., None].astype(np.float32)
    o = grey(orig)
    f = grey(first)
    v3 = np.repeat(v, 3, 2)

    def soft_ratio(sig):
        num, den, w = (cv2.GaussianBlur(x, (0, 0), sig) for x in (o * v3, f * v3, v3))
        return np.clip(num / np.maximum(den, 1e-3), 0.35, 1.3), np.clip((w - 0.04) / 0.2, 0, 1)

    near, tn = soft_ratio(22)
    far, tf = soft_ratio(70)
    g = float(np.clip((o * v3).sum() / max(float((f * v3).sum()), 1.0), 0.35, 1.3))
    wide = far * tf + g * (1 - tf)
    return near * tn + wide * (1 - tn)


def wet_pass(sid, again=False):
    """5. Rain is a layer of its own, on top (rain.py): drawn over the finished picture, the far sheets falling behind
    the people in front. Only for shots listed in rain_shots.json. Reads the picture before the rain
    (cut/layers/<ID>_faces.mp4) and the people's cut-outs (<ID>_front.mp4), so its weight can be set again without
    stacking again: `persons rain <ID>`."""
    cfg = config.get()
    all_wet = rain.shots().get(sid)
    if all_wet and all_wet.get("by_hand"):                # a note only: that shot's rain is made by hand
        return ""
    wet = rain.entry(sid)
    dry, fm = work_dir() / f"{sid}_faces.mp4", work_dir() / f"{sid}_front.mp4"
    if not wet and dry.is_file() and again:              # taken off the rain list: the picture before the rain
        write(cfg.post / f"{sid}.mp4", read(dry))
        return "no rain layer (the shot is not on the rain list)"
    if not wet or not (dry.is_file() and fm.is_file()):
        return ""
    fr = read(dry)
    mats = [m.astype(np.float32) / 255.0 for m in read(fm, grey=True)]
    write(cfg.post / f"{sid}.mp4", rain.layer(fr, wet, mats))
    return rain.describe(wet)


def _matte(clip, matte, size):
    r = config.run_tool("layers.matte", [clip, matte, "--wait", "--size", f"{size[0]}x{size[1]}"],
                        capture_output=True, text=True)
    return None if not r.returncode else (r.stderr or r.stdout)[-400:]


def do_comp(sid, picks):
    from filmkit.edit import cut
    cfg = config.get()
    s = board_shot(sid)
    if boardio.is_picked(s) and "reopened" not in picks:  # reopened=1: only for an approved shot that a note of the
        print(sid, "is picked on the board: it is done, not rebuilt")   # director's own has reopened
        return
    sc = shots()[sid]
    song_in, song_out = boardio.span(s)
    n = round(song_out * FPS) - round(song_in * FPS)
    work, post = work_dir(), cfg.post
    work.mkdir(parents=True, exist_ok=True)
    post.mkdir(parents=True, exist_ok=True)
    plain = "plain" in picks                              # no relight, no shadow: the stack as it was at first
    L, used = [], []
    for k, layer in enumerate(sc["layers"]):              # 1. every layer: its take, its stretch, its cut-out
        tk = take_of(sid, layer)
        want = picks.get(layer["name"])
        if want:
            tk = next((p for p in extra_dir().glob(f"PL_{sid}_{layer['name']}_*.mp4") if want in p.name), tk)
        if not tk:
            print(sid, "layer", layer["name"], "has no take yet")
            return
        if layer.get("tall") is not None:
            tk = widen(tk, sid, layer)
        lead = float((s.get("workflow_params") or {}).get("lead_in", 0.6))   # a voice-driven layer starts on the line
        if layer["name"] + "@" in picks or "at" in layer or layer.get("lip"):
            at = float(picks.get(layer["name"] + "@", layer.get("at", lead)))
        else:
            at, live = liveliest(tk, n)
            print(sid, layer["name"], f"read from {at:.2f} s ({live:.2f} of change a frame)")
        sp = float(picks.get(layer["name"] + "x", layer.get("speed", 1.0)))     # 1.35 = that much faster than the take
        fr = read(tk, round(at * FPS), int(np.ceil(n * sp)) + 1)
        if layer.get("freeze") and fr:                    # a take that ends covered (a palm over the lens) holds its
            fr = fr + [fr[-1]] * max(0, int(np.ceil((n - 1) * sp)) + 2 - len(fr))   # last frame when it runs out
        fr = [fr[min(round(i * sp), len(fr) - 1)] for i in range(n)] if len(fr) > (n - 1) * sp else fr[:0]
        if len(fr) < n:
            print(sid, layer["name"], f"take is short: {n} frames at x{sp} from {at} s do not fit")
            return
        if layer.get("mirror"):                           # the take flipped left to right (so that a person walks
            fr = [cv2.flip(f, 1) for f in fr]             # into someone on the other side of the frame)
        stem = (f"{sid}__{layer['name']}_{tk.stem[-15:]}_{round(at * 100)}"
                + (f"_x{round(sp * 100)}" if sp != 1.0 else "") + ("_m" if layer.get("mirror") else ""))
        clip = work / f"{stem}.mp4"
        write(clip, fr)
        if layer.get("hold", True):
            note = cut.hold_light(tk, clip)               # the edit's own light hold: H3 lifts dark frames as it goes
            fr = read(clip)
            if note:
                print(sid, layer["name"], note)
        used.append(f"{layer['name']}={tk.name}@{at:.2f}")
        a = None
        if k and layer.get("key") == "green":
            raw, fr = green_key(fr)
            a = soft(raw)
            print(sid, layer["name"], f"keyed off green: covers {float((a > 0.5).mean()):.0%} of the frame")
        elif k and layer.get("key") == "diff":
            a = soft(diff_key(tk, fr))
        elif k:
            matte = work / f"{stem}_matte.mp4"
            if not matte.is_file():
                err = _matte(clip, matte, SIZE)
                if err:
                    print(sid, layer["name"], "cut-out FAILED:", err)
                    return
            raw = read(matte, grey=True)[:n]
            for j, (x0, y0, x1, y1) in enumerate(layer.get("also", [])):
                # The cut-out model keeps the one figure it finds most striking: in an over-the-shoulder pair it kept
                # the face and dropped the head and shoulder in the foreground. So a part of the frame can be cut out
                # again by itself and added.
                X0, Y0 = round(x0 * SIZE[0]) // 2 * 2, round(y0 * SIZE[1]) // 2 * 2
                X1, Y1 = round(x1 * SIZE[0]) // 2 * 2, round(y1 * SIZE[1]) // 2 * 2
                part, pm = work / f"{stem}_also{j}.mp4", work / f"{stem}_also{j}_matte.mp4"
                if not pm.is_file():
                    write(part, [np.ascontiguousarray(f[Y0:Y1, X0:X1]) for f in fr])
                    err = _matte(part, pm, (X1 - X0, Y1 - Y0))
                    if err:
                        print(sid, layer["name"], "second cut-out FAILED:", err)
                        return
                for k2, g in enumerate(_frames(pm, grey=True)[:len(raw)]):
                    g = cv2.resize(g, (X1 - X0, Y1 - Y0))
                    raw[k2] = raw[k2].copy()
                    raw[k2][Y0:Y1, X0:X1] = np.maximum(raw[k2][Y0:Y1, X0:X1], g)
            a = soft(raw)
        if a is not None and layer.get("zone"):           # keep the cut-out to this part of the frame (x0, y0, x1, y1)
            x0, y0, x1, y1 = layer["zone"]
            z = np.zeros(a.shape[1:], np.float32)
            z[round(y0 * SIZE[1]):round(y1 * SIZE[1]), round(x0 * SIZE[0]):round(x1 * SIZE[0])] = 1
            a = a * cv2.GaussianBlur(z, (0, 0), 12)
        if a is not None and layer.get("key") == "diff":   # kept to look at, as the model's cut-outs are
            write(work / f"{stem}_matte.mp4", [cv2.cvtColor(np.uint8(m * 255), cv2.COLOR_GRAY2BGR) for m in a])
        if a is not None and layer.get("key") != "green":
            print(sid, layer["name"], f"covers {float((a > 0.5).mean()):.0%} of the frame")
        if a is not None and layer.get("whole_from") is not None:
            # From this second of its take on, the layer is used whole (over four frames): a hand that has come up to
            # the lens is a dark blur the cut-out model lets go of, and the people behind would show through it.
            for i in range(len(a)):
                kk = float(np.clip((at + i * sp / FPS - float(layer["whole_from"])) * FPS / 4, 0, 1))
                a[i] = a[i] + (1 - a[i]) * kk
        if a is not None and layer.get("blur"):           # a front row is out of focus: the take draws it sharp
            q = float(layer["blur"])
            fr = [cv2.GaussianBlur(f, (0, 0), q) for f in fr]
            a = np.stack([cv2.GaussianBlur(m, (0, 0), q) for m in a])
        elif a is None and layer.get("blur"):             # the base layer has no cut-out: the person and the place
            fr = [cv2.GaussianBlur(f, (0, 0), float(layer["blur"])) for f in fr]   # behind them go soft together
        first = cv2.flip(read(tk, 0, 1)[0], 1) if layer.get("mirror") else read(tk, 0, 1)[0]
        if a is not None and layer.get("move"):           # a cut-out person slid sideways or down, in pixels of the
            M = np.float32([[1, 0, layer["move"][0]], [0, 1, layer["move"][1]]])   # picture: room for the one behind
            fr = [cv2.warpAffine(f, M, SIZE, borderMode=cv2.BORDER_REPLICATE) for f in fr]
            a = np.stack([cv2.warpAffine(m, M, SIZE) for m in a])
            first = cv2.warpAffine(cv2.resize(first, SIZE), M, SIZE, borderMode=cv2.BORDER_REPLICATE)
        L.append({"name": layer["name"], "fr": [f.astype(np.float32) for f in fr], "a": a, "first": first,
                  "light": layer.get("relight", True),
                  "shade": layer.get("shade", layer.get("key") != "diff")})   # a difference cut-out brings its shadow
    orig = cv2.resize(cv2.imread(str(cfg.at_root(s["start_frame"]))), SIZE, interpolation=cv2.INTER_AREA)
    if not plain:                                         # 2. each layer takes the light it has in the shot's own frame
        k5 = np.ones((9, 9), np.uint8)
        for k, lay in enumerate(L):
            front = np.zeros(SIZE[::-1], np.float32)
            for m in L[k + 1:]:
                front = np.maximum(front, cv2.dilate(m["a"][0], k5))
            own = np.ones(SIZE[::-1], np.float32) if lay["a"] is None else cv2.erode(lay["a"][0], k5)
            valid = own * (1 - np.clip(front * 1.5, 0, 1))
            if not lay["light"] or valid.mean() < 0.01:
                continue
            g = relight(orig, lay["first"], valid)
            lay["fr"] = [f * g for f in lay["fr"]]
            print(sid, lay["name"], f"relit to the shot's frame: x{float(g[valid > 0.5].mean()):.2f} where seen, "
                                    f"x{float(g.min()):.2f}-{float(g.max()):.2f} over the frame")
    out = L[0]["fr"]
    for lay in L[1:]:                                     # 3. stacked back to front, each shading what is behind it
        for i in range(n):
            m = lay["a"][min(i, len(lay["a"]) - 1)]
            if not plain and lay["shade"]:                # "shade": false = this person stands BEHIND the base
                sh = cv2.GaussianBlur(m, (0, 0), 16)
                out[i] = out[i] * (1 - SHADOW * sh * (1 - m))[..., None]
            out[i] = lay["fr"][i] * m[..., None] + out[i] * (1 - m[..., None])
    dst = post / f"{sid}.mp4"
    stack = work / f"{sid}_stack.mp4"
    write(stack, [np.uint8(np.clip(f, 0, 255)) for f in out])
    one = False
    kept = work / f"{sid}_one.mp4"                        # keepone=1: the redrawn picture from last time is used again
    if "keepone" in picks and kept.is_file():
        shutil.copyfile(kept, dst)
        one = True
        print(sid, "the one-photograph pass from last time is kept")
    elif not plain and "nounify" not in picks:            # 4. redrawn lightly as one photograph (unify.py)
        words = f"{s.get('motion_prompt') or s.get('action') or ''} {ONE}".strip()
        r = config.run_tool("layers.unify", [stack, dst, "--prompt", words, "--sigmas",
                                             picks.get("sigmas", sc.get("sigmas", "0.45,0.2,0.0")), "--behind",
                                             "--keep-light"], capture_output=True, text=True)
        one = r.returncode == 0
        print(sid, ((r.stdout or "").strip().splitlines() or ["no output"])[-1][-200:] if one else
              "re-render as one picture FAILED, the stack is used: " + (r.stderr or r.stdout or "")[-300:])
    if not one:
        shutil.copyfile(stack, dst)
    if not plain:
        if one and "keepone" not in picks:
            shutil.copyfile(dst, kept)                    # the redrawn picture, before faces and rain
        fronts = []
        for i in range(n):
            f = np.zeros(SIZE[::-1], np.float32)
            for lay in L[1:]:
                f = np.maximum(f, lay["a"][min(i, len(lay["a"]) - 1)])
            fronts.append(cv2.cvtColor(np.uint8(np.clip(f, 0, 1) * 255), cv2.COLOR_GRAY2BGR))
        fm, faces = work / f"{sid}_front.mp4", work / f"{sid}_faces.mp4"
        write(fm, fronts)
        shutil.copyfile(dst, faces)
        if one:                                           # 4b. small faces come back from the stack (keepfaces.py)
            r = config.run_tool("layers.keepfaces", [stack, dst, faces, "--inside", fm, "--under",
                                                     str(sc.get("faces_under", 120))],
                                python=cfg.comfy_python, capture_output=True, text=True)
            print(sid, ((r.stdout or "").strip().splitlines() or ["no output"])[-1][-200:] if not r.returncode else
                  "small faces NOT kept: " + (r.stderr or r.stdout or "")[-300:])
            if r.returncode:
                shutil.copyfile(dst, faces)
            shutil.copyfile(faces, dst)
        note = wet_pass(sid)                              # 5. rain, where the shot has it, as its own layer on top
        if note:
            print(sid, note)
    d0 = float(np.abs(np.clip(out[0], 0, 255) - orig.astype(np.float32)).mean())
    (post / f"{sid}.persons.json").write_text(json.dumps({"layers": used, "frames": n, "relit": not plain,
                                                          "one_picture": one}, indent=1), encoding="utf-8")
    print(sid, "->", dst, n, "frames;", ", ".join(used),
          f"| first frame differs from the shot's frame by {d0:.1f} of 255")
    ca = post / f"{sid}.comeapart.json"                   # a later pass was made on top of this clip: it is gone now
    if ca.is_file():
        print(f"{sid} !! THE COME-APART PASS IS GONE: this rebuild replaced the clip it had worked on.")
        print(f"{sid} !! Its cut-outs were tracked on the old picture: make them again (layers/samtrack.py), look at")
        print(f"{sid} !! them, then run that")
        print(f"{sid} !! pass again with the settings in {ca.name}: "
              + " ".join(json.loads(ca.read_text(encoding="utf-8")).get("args", [])))


def state(table):
    for sid, sc in table.items():
        s = board_shot(sid)
        print(sid, s.get("status"), "|", " ".join(
            f"{lay['name']}:{'frame' if frame_of(sid, lay).is_file() else '-'}/{'take' if take_of(sid, lay) else '-'}"
            for lay in sc["layers"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="state", choices=["frames", "jobs", "comp", "rain", "pending", "state"])
    ap.add_argument("ids", nargs="?", default="", help="shot ids, comma separated")
    ap.add_argument("picks", nargs="*", help="comp: <layer>=<part of a take's name>, <layer>@=<seconds>, "
                                            "<layer>x=<speed>, reopened=1, plain=1, nounify=1, keepone=1, sigmas=...")
    ap.add_argument("--par", type=int, default=3, help="frames: pictures painted at once")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    table = shots()
    ids = [i for i in boardio.ids(a.ids) if i in table]
    for i in boardio.ids(a.ids):
        if i not in table:
            print(i, "is not in film.json persons or persons_more.json: skipped")
    if a.cmd == "frames":
        do_frames(ids, a.par)
    elif a.cmd == "jobs":
        do_jobs(ids)
    elif a.cmd == "comp":
        picks = dict(p.split("=", 1) for p in a.picks if "=" in p)
        for sid in ids:
            do_comp(sid, picks)
    elif a.cmd == "rain":                                 # the rain layer again, after its weight changed
        for sid in ids:
            print(sid, wet_pass(sid, True) or "no rain: not in rain_shots.json, or not stacked since the rain step "
                                              "was added")
    elif a.cmd == "pending":                              # how many layers have a frame and no take (for a batch)
        print(sum(1 for sid in ids for lay in table[sid]["layers"]
                  if frame_of(sid, lay).is_file() and not take_of(sid, lay)))
    else:
        state(table)


if __name__ == "__main__":
    main()
