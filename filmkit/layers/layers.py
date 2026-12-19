"""Layered lipsync shots: the singer sings in front of a background that moves. Needs ComfyUI (for the cut-outs).

Always animate the backgrounds: a place that moves is much of what makes a shot read as real. A lipsync take driven
by a voice moves the singer and freezes the place behind them (in one film 23 of 27 lipsync takes had a background
that did not move at all: measure/background_motion.py). With several people in a shot, each gets a layer of their
own (persons.py).

Per shot: an empty plate of its frame (plates.py -> shoot/plates/<ID>_plate.png), set in motion on its own by H3
(a take_extra.json job named BG_<ID>, rendered by takes/take.py -> takes/extra/BG_<ID>_s<seed>_<time>.mp4); the
singer's lipsync take (the shot's source take, boardio.source_take) cut to the line (timing/trim.py), cut out frame by
frame (BiRefNet through ComfyUI, matte.py) and laid over it (comp.py). Where other people share the singer's frame
they belong to the background layer: the singer's cut-out is kept only where the frame differs from the plate's own
cut-out (film.json layers.<ID>.others).

  python -m filmkit.layers.layers state                  what each layered shot has and still needs
  python -m filmkit.layers.layers comp <ID,ID|ready>     trim, cut out, composite -> cut/post/<ID>.mp4 (the edit plays
        [--reopened] [--take <clip> --lead 0.6]          that); then board/boardsync.py shows it on the board

A layered shot is a sung shot (board kind "LS") that has a plate. A picked shot is never rebuilt, unless a note of the
director's own reopened it: `comp <ID> --reopened` (the pick and the status stay theirs). --take builds from a take
that is not on the board (a candidate from takes/liptry.py) for a comparison; the board's pick and takes stay as they
are. The take is read lipshift.json's frames earlier (measure/lipshift.py), so the lipsync timing correction is built
in. The cut-out queues behind whatever ComfyUI is doing (--wait); the render tools wait for it.

Per-shot settings, film.json "layers" (all optional):
  {"SHOT01": {"others": true,        other people in the singer's frame: they stay in the background layer
              "hold_level": true,    the background's brightness drifts for no reason: hold it at its first frame's
              "own_light": 0.92,     the background is a DIFFERENT room from the take's: only its focus is matched,
                                     its light is its own, times this
              "bg_at": 0.0,          where the background clip is read from (default 0.8 s: its first moments are
                                     still waking up; 0 when its action starts at once or it grows new lights later)
              "relight": {"temp": 0.9, "sat": 0.78, "gain": 0.8, "wrap": 1.0}}}
                                     the singer's take was lit for another room: a colour-temperature shift of the
                                     whole layer (0 = as shot, 1 = cold) and how much of the room's light wraps round
                                     the edge (a hue key left warm blotches on skin; this does not)
A shot listed in rain_shots.json gets the rain layer on top (rain.py).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import boardio, config
from filmkit.layers import rain
from filmkit.layers.common import FPS, frames, write

BG_START = 0.8                      # seconds into the background clip: its first moments are still waking up
LUM = np.array([0.0722, 0.7152, 0.2126], np.float32)


def settings(sid):
    return config.film("layers").get(sid, {})


def cool(f, temp, sat, gain):
    x = (f.astype(np.float32) / 255.0) ** 2.2
    y = x * np.array([1 + 0.55 * temp, 1 - 0.02 * temp, 1 - 0.36 * temp], np.float32)          # B, G, R in linear light
    y = y * ((x * LUM).sum(2, keepdims=True) / np.maximum((y * LUM).sum(2, keepdims=True), 1e-5))  # brightness kept
    g = (y * LUM).sum(2, keepdims=True)
    y = g + (y - g) * sat
    return (np.clip(y * gain, 0, 1) ** (1 / 2.2) * 255.0 + 0.5).astype(np.uint8)


def parts(s, take=None, lead=0.6):
    cfg = config.get()
    sid = s["id"]
    plate = cfg.shoot / "plates" / f"{sid}_plate.png"
    bg = sorted(cfg.extra_takes.glob(f"BG_{sid}_s*_*.mp4"), key=lambda q: q.stat().st_mtime)  # newest: a retake has
    tk = boardio.source_take(s)                                                                 # another seed
    if take:                                              # a take that is not on the board: build from it, for a
        tk = {"path": cfg.rel(take), "params": {"lead_in": lead}}       # comparison; the board stays as it is
    return plate if plate.is_file() else None, bg[-1] if bg else None, tk


def run(module, args):
    r = config.run_tool(module, args, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"FAILED {module}: {(r.stderr or r.stdout)[-600:]}")
    return r.stdout


def match_bg(bg, take, matte, out, n, light=True, soft=None, dim=1.0, level=False, start=BG_START):
    """The moving background, made to sit behind the singer the way the room does in their own take: the same focus
    and the same light. A plate is painted sharp and the background take keeps it sharp, but the take has the room out
    of focus behind the singer and graded darker: laid in as it comes, the room looks pasted on. Focus: the blur whose
    fine detail matches the take's room (measured outside the cut-out). Light: mean and spread of each Lab channel
    there."""
    T, M = frames(take), frames(matte)
    B = frames(bg)[round(start * FPS):]
    while len(B) < n:                                    # a short background plays back and forth, never jumps
        B = B + B[-2:0:-1]
    B = [cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA) for f in B[:n]]
    t0 = cv2.resize(T[0], (1280, 720))
    m0 = cv2.resize(M[0][..., 0] if M[0].ndim == 3 else M[0], (1280, 720))
    room = cv2.erode((m0 < 12).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0     # well clear of the edge
    if room.mean() < 0.05:
        room = m0 < 12

    def detail(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F))[room].mean())
    want = detail(t0)
    sig = min((0.0, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12),
              key=lambda q: abs(detail(cv2.GaussianBlur(B[0], (0, 0), q) if q else B[0]) - want))
    if soft is not None:
        sig = soft                                       # set by hand: lit rain in the take's room reads as fine
    blur = (lambda f: cv2.GaussianBlur(f, (0, 0), sig)) if sig else (lambda f: f)    # detail, so the measure picks
    lt = cv2.cvtColor(t0, cv2.COLOR_BGR2LAB).astype(np.float32)[room]                 # no blur
    lb = cv2.cvtColor(blur(B[0]), cv2.COLOR_BGR2LAB).astype(np.float32)[room]
    gain = np.clip(lt.std(0) / np.maximum(lb.std(0), 1e-3), 0.5, 2.0)
    gain[1:] = np.clip(gain[1:], 0.75, 1.3)              # colour: a near-black plate doubled its faint cast to green
    off = lt.mean(0) - lb.mean(0) * gain
    if not light:
        # A rain shot: the take's room is full of lit rain and the dry background has none until the rain layer goes
        # on, so matching their averages lifts the dry room to a flat milky teal. The frame was painted over this same
        # plate, so the plate's own light is already the right one: only the focus is matched.
        gain, off = np.array([dim, 1, 1], np.float32), np.zeros(3, np.float32)
    res = []
    for f in B:
        lab = cv2.cvtColor(blur(f), cv2.COLOR_BGR2LAB).astype(np.float32) * gain + off
        res.append(cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR))
    # Held at its first frame's brightness: a lamp told to "flicker faintly once" went half dark for a second, and a
    # wall grew a third brighter over seven seconds, while the singer in front, lit by that lamp, stayed as they were.
    # Local movement stays; only the whole picture's level is held. Not for a background whose light is the event (a
    # door behind the singer opening on white light).
    k = np.ones(len(res))
    if level:
        lv = np.array([float(cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY).mean()) for f in res])
        k = np.clip(lv[0] / np.maximum(lv, 1e-3), 0.6, 1.7)
        k = np.convolve(np.pad(k, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        res = [np.uint8(np.clip(f.astype(np.float32) * q, 0, 255)) for f, q in zip(res, k)]
    write(out, res)
    return (f"background matched to the take: blur {sig} px, light x{gain[0]:.2f} {off[0]:+.0f}, "
            f"colour a {off[1]:+.0f} b {off[2]:+.0f}; level held x{k.min():.2f}-{k.max():.2f}")


def alone(sid, take, matte, plate, work, stem):
    """The singer alone, when other people share their frame: drop what the plate's own cut-out also holds."""
    use = work / f"{stem}_matte_her.mp4"
    if use.is_file():
        return use
    fm, pm = work / f"{sid}_frame_mask.png", work / f"{sid}_plate_mask.png"
    first = work / f"{sid}_first.png"
    cv2.imwrite(str(first), frames(take)[0])
    run("layers.matte", [first, fm, "--wait"])
    run("layers.matte", [plate, pm, "--wait"])
    a = cv2.resize(cv2.imread(str(fm), 0), (1280, 720)) > 127
    b = cv2.dilate((cv2.resize(cv2.imread(str(pm), 0), (1280, 720)) > 127).astype(np.uint8),
                   np.ones((21, 21), np.uint8)) > 0
    her = (a & ~b).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(her)
    her = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    region = cv2.GaussianBlur(cv2.dilate(her, np.ones((61, 61), np.uint8)).astype(np.float32), (0, 0), 6)
    keep = region * (1 - cv2.GaussianBlur(cv2.erode(b.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32),
                                          (0, 0), 3) * (1 - cv2.GaussianBlur(her.astype(np.float32), (0, 0), 3)))
    mf = [cv2.resize(f[..., 0], (1280, 720)) for f in frames(matte)]
    write(use, [np.clip(m.astype(np.float32) * keep, 0, 255).astype(np.uint8) for m in mf], grey=True)
    print(sid, "the singer alone: kept", round(float(her.mean()), 3), "of the frame's cut-out area")
    return use


def comp(s, reopened=False, take=None, lead=0.6):
    from filmkit.edit import cut
    from filmkit.measure import lipshift
    cfg = config.get()
    sid = s["id"]
    if boardio.is_picked(s) and not reopened:            # reopened: only for an approved shot that a note of the
        print(sid, "is picked on the board: it is done, not rebuilt")   # director's own has reopened
        return
    plate, bg, tk = parts(s, take, lead)
    if not (plate and bg and tk):
        print(sid, "not ready:", "plate" if not plate else "", "background" if not bg else "",
              "take" if not tk else "")
        return
    st = settings(sid)
    work = cfg.cut / "layers"
    work.mkdir(parents=True, exist_ok=True)
    song_in, song_out = boardio.span(s)
    n = round(song_out * FPS) - round(song_in * FPS)
    src = cfg.at_root(tk["path"])
    lead = float((tk.get("params") or {}).get("lead_in", 0.6) or 0)
    late = lipshift.shifts().get(sid, 0)                  # the film-wide timing correction: the models draw the mouth
    lead = max(0.0, lead - late / FPS)                    # early, so the take is read that many frames EARLIER and
    stem = f"{sid}__{src.stem[-22:]}" + (f"_k{late}" if late else "")   # its picture lands that much later
    tk_clip, matte = work / f"{stem}_take.mp4", work / f"{stem}_matte.mp4"
    if not tk_clip.is_file():
        run("timing.trim", [src, tk_clip, "--seconds", f"{n / FPS:.4f}", "--speed", "1.0", "--start", str(lead)])
        print(sid, "trimmed from", lead, "s", cut.hold_light(src, tk_clip))     # the edit's own light hold
    if not matte.is_file():
        print(sid, run("layers.matte", [tk_clip, matte, "--wait", "--size", "1280x720"]).strip()[-120:])
    use = alone(sid, tk_clip, matte, plate, work, stem) if st.get("others") else matte
    bgm = work / f"{stem}_bg.mp4"
    wet = rain.entry(sid)
    own = st.get("own_light")
    print(sid, match_bg(bg, tk_clip, use, bgm, n, light=not wet and own is None, soft=(wet or {}).get("blur"),
                        dim=(wet or {}).get("dim", own if own is not None else 1.0),
                        level=bool(wet) or bool(st.get("hold_level")), start=float(st.get("bg_at", BG_START))))
    out = work / f"{stem}_comp.mp4"
    rl = st.get("relight")
    lit = tk_clip
    if rl:                                                # the singer's layer re-lit for the room they are now in
        lit = work / f"{stem}_take_relit.mp4"
        write(lit, [cool(f, rl.get("temp", 0.0), rl.get("sat", 1.0), rl.get("gain", 1.0)) for f in frames(tk_clip)])
    run("layers.comp", [lit, use, bgm, out, "--fps", str(FPS), "--size", "1280x720", "--bg-start", "0"])
    fr = frames(out)
    note = ""
    if rl and rl.get("wrap"):
        mm = [cv2.resize(f[..., 0], (1280, 720)).astype(np.float32) / 255.0 for f in frames(use)]
        bb = [cv2.resize(f, (1280, 720)).astype(np.float32) for f in frames(bgm)]
        for i, f in enumerate(fr):
            m, b = mm[min(i, len(mm) - 1)], bb[min(i, len(bb) - 1)]
            edge = np.clip(cv2.GaussianBlur(1 - m, (0, 0), 9) * 2.2, 0, 1) * m
            fr[i] = np.clip(f.astype(np.float32) + cv2.GaussianBlur(b, (0, 0), 25) * edge[..., None] * rl["wrap"],
                            0, 255).astype(np.uint8)
        note = f"; the singer's layer re-lit (temperature {rl.get('temp', 0.0)}, edge light {rl['wrap']})"
    fr = (fr + [fr[-1]] * n)[:n]                          # the board's exact frame count
    if wet:                                               # rain is a layer of its own, on top
        mats = [cv2.resize(f[..., 0], (1280, 720)).astype(np.float32) / 255.0 for f in frames(use)]
        fr = rain.layer(fr, wet, mats)
        note += "; " + rain.describe(wet)
    cfg.post.mkdir(parents=True, exist_ok=True)
    write(cfg.post / f"{sid}.mp4", fr)
    lipshift.mark(sid, late, "built in: the take read that much earlier")
    print(sid, "->", cfg.post / f"{sid}.mp4", n, "frames; take", src.name, f"from {lead:.3f} s", "over", bg.name + note)


def layered(cfg):
    return [s for s in boardio.shots()
            if boardio.is_sung(s) and (cfg.shoot / "plates" / f"{s['id']}_plate.png").is_file()]


def state(cfg, take=None, lead=0.6):
    for s in layered(cfg):
        plate, bg, tk = parts(s, take, lead)
        done = cfg.post / f"{s['id']}.mp4"
        fresh = (done.is_file() and bg and tk and
                 done.stat().st_mtime > max(bg.stat().st_mtime, cfg.at_root(tk["path"]).stat().st_mtime))
        print(f"{s['id']:7} {s.get('status', ''):9} background {'yes' if bg else 'NO '}  "
              f"take {Path(tk['path']).name[-44:] if tk else 'NO'}"
              f"  composite {'current' if fresh else ('STALE' if done.is_file() else 'no')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="state", choices=["state", "comp"])
    ap.add_argument("ids", nargs="?", default="", help="comp: shot ids (comma separated), or 'ready'")
    ap.add_argument("--reopened", action="store_true", help="rebuild a picked shot a note of the director reopened")
    ap.add_argument("--take", help="build from this take instead of the board's (a comparison; the board is untouched)")
    ap.add_argument("--lead", type=float, default=0.6, help="with --take: its lead-in in seconds")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    if a.cmd == "state":
        state(cfg, a.take, a.lead)
        return
    want = boardio.ids(a.ids)
    if not want:
        sys.exit("comp needs shot ids, or 'ready'")
    for s in layered(cfg):
        if s["id"] in want or (want == ["ready"] and all(parts(s, a.take, a.lead))):
            comp(s, reopened=a.reopened and s["id"] in want, take=a.take, lead=a.lead)


if __name__ == "__main__":
    main()
