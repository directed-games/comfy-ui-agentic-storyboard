"""A spinning fan (any rigid rotor) between the lens and the scene: a layer of its own, on top of a finished shot.

  python -m filmkit.layers.rotor --rotor <rotor on green.png> (--shot ID | --in <clip> --out FILE --song-in S)
        [--from-post] [--blades 3] [--hub 640,360] [--radius 500] [--face x,y] [--window 28] [--dim 0.55] [--blur 7]
        [--veil 1.0] [--slow N --keep-clear] [--beat S] [--sheet <jpg>]

Why it exists: a video model asked to keep a blurred blade turning in the foreground of a background take drew one
giant slab, and the singer's cut-out was then laid OVER it: the singer floated on top of the fan. A rigid thing that
turns is not a job for a video model (the same lesson as rain): it is a still of the thing, turned by arithmetic.

How: the rotor is a photograph on plain green (image model: "one fan rotor seen exactly along its axis, flat green
background"). It is keyed, unwrapped round its hub, and for every frame smeared over the arc it travels while the
shutter is open (180 degrees), turned to that frame's angle, wrapped back, thrown out of focus and laid over the
picture: scene, then people, then fan. So the fan is in front of everybody, as it is in the room.

Speed is chosen, not guessed: a real fan turns far faster than 24 pictures a second can follow, so what a camera sees
is a soft dark veil whose bands crawl round slowly (the wagon-wheel effect). The crawl is set to ONE blade per beat of
the song (beats.json from audio/listen, or --beat) and its phase so the clear gap is over --face on every beat: the
face brightens on the kick, by physics and not by an effect. --window narrows each blade to that many degrees (a paddle
blade smeared at speed closes the gaps and the veil goes flat and heavy).

--slow N turns it into the other fan a camera can see: a heavy rotor idling in the draught, one blade every N beats,
every blade readable and solid (give it --window 0 so the blades are as photographed, and a rotor with SLIM blades:
wide paddles hide the singer). --keep-clear then holds the gap over the face for the whole shot: a blade across a
singing mouth is a lipsync fault, not a style (a close-up behind a fan worked with --slow 12 --window 0 --keep-clear).

With --shot: reads cut/layers/<ID>_nofan.mp4 (--from-post first copies the current cut/post/<ID>.mp4 there, so run it
once after the layered shot is built) and writes cut/post/<ID>.mp4, keeping the shot's lipsync timing marker
(measure/lipshift). The rotor defaults to shoot/plates/<ID>_rotor_green.png. A picked shot is not touched.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from filmkit import config
from filmkit.layers import cvio

NTH, NR = 1440, 512                                     # the unwrapped rotor: a quarter of a degree a row


def key(img):
    """Green screen to (colour without the spill, alpha)."""
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    a = 1 - np.clip((g - np.maximum(r, b) - 25) / 60, 0, 1)
    a = cv2.GaussianBlur(cv2.erode(a, np.ones((3, 3), np.uint8)), (0, 0), 0.8)
    f[..., 1] = np.minimum(g, np.maximum(r, b))          # no green left in the edges
    return f, a


def unwrap(img, a):
    """(premultiplied colour, alpha) as angle x radius, round the rotor's own centre."""
    ys, xs = np.nonzero(a > 0.5)
    cx, cy = float(xs.mean()), float(ys.mean())          # blades at even spacing: the centroid is the axis
    rad = float(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).max()))
    pm = np.dstack([img * a[..., None], a])
    pol = cv2.warpPolar(pm, (NR, NTH), (cx, cy), rad, cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR)   # rows = angle
    return pol.astype(np.float32), (cx, cy, rad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cvio.add_target_args(ap)
    ap.add_argument("--in", dest="src",
                    help="the shot without the fan (default with --shot: cut/layers/<ID>_nofan.mp4)")
    ap.add_argument("--from-post", action="store_true")
    ap.add_argument("--song-in", type=float, help="where the shot starts in the song (default with --shot: song_in)")
    ap.add_argument("--rotor")
    ap.add_argument("--blades", type=int, default=3)
    ap.add_argument("--hub", default="640,360")
    ap.add_argument("--radius", type=float, default=500)
    ap.add_argument("--face", help="x,y the clear gap is kept over (default: the middle of the picture)")
    ap.add_argument("--window", type=float, default=28)
    ap.add_argument("--dim", type=float, default=0.55)
    ap.add_argument("--blur", type=float, default=7)
    ap.add_argument("--veil", type=float, default=1.0)
    ap.add_argument("--beat", type=float, help="seconds a beat (default: from beats.json round the shot)")
    ap.add_argument("--sheet")
    ap.add_argument("--slow", type=float, default=0.0, help="beats of the song per blade passing: a heavy fan idling "
                    "in the draught, every blade readable (0 = at working speed: the veil described above)")
    ap.add_argument("--keep-clear", action="store_true", help="with --slow: the gap between two blades is over --face "
                    "at the MIDDLE of the shot, so if the fan turns less than one gap in the shot no blade crosses")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    post, n_board, s = cvio.target(a)
    if a.shot:
        src = Path(a.src) if a.src else cfg.cut / "layers" / f"{a.shot}_nofan.mp4"
        if a.from_post:
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cfg.post / f"{a.shot}.mp4", src)
        rotor = Path(a.rotor) if a.rotor else cfg.shoot / "plates" / f"{a.shot}_rotor_green.png"
        t0 = float(s["song_in"]) if a.song_in is None else a.song_in
    else:
        if not a.src or a.song_in is None:
            sys.exit("without --shot give --in <clip> and --song-in <seconds>")
        src, rotor, t0 = Path(a.src), Path(a.rotor or ""), a.song_in
    if not src.is_file():
        sys.exit(f"no {src}: with --shot run once with --from-post, after the shot is built")
    if not rotor.is_file():
        sys.exit(f"no rotor picture {rotor}: give --rotor <png on plain green>")
    frames = cvio.read(src)
    H, W = frames[0].shape[:2]
    n = n_board or len(frames)
    frames = (frames + [frames[-1]] * n)[:n]
    t1 = t0 + n / fps
    img, al = key(cv2.imread(str(rotor)))
    pol, _ = unwrap(img, al)
    alpha = pol[..., 3]
    nb = a.blades
    # where the blades are: the angular profile of the outer two thirds has one peak a blade
    prof = alpha[:, NR // 3:].mean(1)
    fold = prof[:NTH - NTH % nb].reshape(nb, NTH // nb).mean(0)
    axis = int(np.argmax(cv2.GaussianBlur(np.tile(fold, 3)[:, None], (0, 0), 20)[NTH // nb:2 * NTH // nb, 0]))
    hub_r = int(np.argmax(alpha.mean(0) < 0.97))         # the hub is solid all the way round; the blades start here
    th = np.arange(NTH)
    d = np.abs((th - axis + NTH // (2 * nb)) % (NTH // nb) - NTH // (2 * nb)) * 360.0 / NTH    # degrees from a blade
    win = np.clip((a.window / 2 + 3 - d) / 6, 0, 1).astype(np.float32)                        # soft 6-degree shoulders
    if a.window <= 0:
        win[:] = 1                                                                            # blades as photographed
    ramp = np.clip((np.arange(NR) - hub_r) / 12.0, 0, 1)[None, :]                             # fades in past the hub
    pol = pol * (1 - ramp + ramp * win[:, None])[..., None]
    # speed: one blade of crawl a beat
    beats = cvio.beats()
    inside = [t for t in beats if t0 - 1 <= t <= t1 + 1]
    if a.beat:
        beat = a.beat
    elif len(inside) > 2:
        beat = float(np.median(np.diff(inside)))
    else:
        sys.exit("no beats round the shot in beats.json: give --beat <seconds a beat>")
    passes = fps + 1.0 / beat                  # blade passes a second: just faster than the camera, so it crawls
    if a.slow > 0:
        passes = 1.0 / (beat * a.slow)                   # idling: one blade every `slow` beats, seen as it is
    rev = passes / nb
    per_frame = 360.0 * rev / fps                        # degrees turned between frames
    arc = per_frame / 2                                  # ... and while the shutter is open (180 degrees)
    k = max(1, int(round(arc / 360.0 * NTH)))
    ext = np.vstack([pol, pol[:k]])
    smear = np.cumsum(np.vstack([np.zeros((1, NR, 4), np.float32), ext]), 0)
    smear = (smear[k:k + NTH] - smear[:NTH]) / k         # each row: the mean over the arc that starts there
    hx, hy = (float(v) for v in a.hub.split(","))
    fx, fy = (float(v) for v in a.face.split(",")) if a.face else (W / 2, H / 2)
    face_ang = np.degrees(np.arctan2(fy - hy, fx - hx)) % 360
    first = next((t for t in inside if t >= t0), t0)
    # at `first` the middle of a gap is over the face. Band middle = blade axis + arc/2; gap middle = that + half a gap.
    axis_deg = axis * 360.0 / NTH
    i_first = (first - t0) * fps
    if a.keep_clear:
        i_first = (n - 1) / 2
    phase = face_ang - (axis_deg + arc / 2 + 180.0 / nb) - per_frame * i_first      # rotor angle at frame 0
    size = int(a.radius * 2) + 2
    yy, xx = np.mgrid[0:size, 0:size]
    outside = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) > a.radius
    out = []
    for i, f in enumerate(frames):
        ang = phase + per_frame * i                       # the picture turns by +ang: its rows roll the other way
        rolled = np.roll(smear, int(round(ang / 360.0 * NTH)), axis=0)
        cart = cv2.warpPolar(rolled, (size, size), (size / 2, size / 2), a.radius,
                             cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        cart[outside] = 0
        M = np.float32([[1, 0, hx - size / 2], [0, 1, hy - size / 2]])
        lay = cv2.warpAffine(cart, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        lay = cv2.GaussianBlur(lay, (0, 0), a.blur)       # near the lens: out of focus
        al_ = np.clip(lay[..., 3:4] * a.veil, 0, 1)
        col = lay[..., :3] * a.dim * a.veil
        out.append(np.clip(f.astype(np.float32) * (1 - al_) + col, 0, 255).astype(np.uint8))
    cvio.write(post, out)
    if a.shot and not a.out:
        from filmkit.measure import lipshift
        late = lipshift.shifts().get(a.shot, 0)
        if late:
            lipshift.mark(a.shot, late, "built in: the take read that much earlier (rotor laid over afterwards)")
        post.with_suffix(".rotor.json").write_text(json.dumps({
            "made_by": "rotor", "args": sys.argv[1:], "rev_per_s": round(rev, 3), "beat": round(beat, 4),
            "first_beat": round(first, 3)}, indent=1), encoding="utf-8")
    print(f"-> {post} {len(out)} frames; rotor {rev:.2f} rev/s ({passes:.2f} blades/s, "
          f"{'idling' if a.slow > 0 else 'crawl'} one blade per {beat * (a.slow or 1):.4f} s), blades windowed to "
          f"{a.window:.0f} deg from hub radius {hub_r}/{NR}, clear over the face on the beat at {first:.2f}")
    if a.sheet:
        cvio.sheet(a.sheet, out, [0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n - 1], cols=3)


if __name__ == "__main__":
    main()
