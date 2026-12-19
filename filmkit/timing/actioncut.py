"""An action shot cut from a take at real-life speed -> cut/post/<ID>.mp4 (the edit plays that file).

Video diffusion makes people move too slowly, with the delayed reaction typical of the models: a door takes 1.5 s to
fall and a person 2 s to notice it. What fixed the hardest case (officers breaking a door in and a woman throwing
herself back from her desk):

  1. THE START FRAME IS ALREADY MID-ACTION. A frame of a closed door gives a take that waits, then opens the door
     slowly. A frame of the door already off its hinges, splinters in the air, torches through the dust, gives a take
     that has nowhere to wait. The cause is in the first frame, not in the prompt.
  2. ONE CONTINUOUS ACTION, rendered longer than the shot (5 s for a 3.5 s shot), cut from frame 0: nothing is trimmed
     off the head, because the head is the hit.
  3. THE TAKE IS RE-TIMED IN PARTS, each part at the speed its own event has in life (timing/retime.py: frames are made
     from the ones they skip, with the motion blur of a real shutter). A real door is down in half a second and a
     person is turning before it lands. So: the hit at 2.5-3x, the reaction at about 1.1x with its holds ironed out.

  python -m filmkit.timing.actioncut <ID> <take.mp4> <part> [<part> ...] [--out <file.mp4>] [--size 1280x720]
     part = from-to:frames[:gamma]   seconds of the take, frames of the result; gamma omitted = one even speed,
                                     0.4-0.7 = ironed (faster where little moves)
                                     from later than to = that stretch played BACKWARDS (a light that dies in the take
                                     is a light that arrives in the shot)
  python -m filmkit.timing.actioncut SHOT01 takes/SHOT01_door.mp4 0-1.54:14 1.54-4.75:70:0.5

The parts must add up to the shot's length on the board (song_in to song_out at the film's frame rate). A picked shot
is never rebuilt. Then put it on the board: board/boardsync.py <ID>.
--out <file.mp4> writes a candidate there instead (the film and the board are not touched; any length).
For a crowd that pumps fists on shouted syllables, timing/punches.py names the frames to cut the parts on.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2

from filmkit import boardio, config
from filmkit.timing import retime


def parse_part(p):
    span, n, *g = p.split(":")
    a, b = span.split("-")
    return float(a), float(b), int(n), (float(g[0]) if g else None)


def build(take, parts, size, fps):
    """The frames of the result (BGR, at `size`), part by part."""
    w, h = size
    spec = [parse_part(p) for p in parts]
    back = [x[0] > x[1] for x in spec]
    spec = [(min(a, b), max(a, b), n, g) for a, b, n, g in spec]
    frames = []
    with tempfile.TemporaryDirectory() as d:
        for i, (a, b, n, g) in enumerate(spec):
            out = Path(d) / f"p{i}.mp4"
            if g is None:
                line = retime.retime(take, out, n, start=a, end=b, even=True, fps_out=fps)
            else:
                line = retime.retime(take, out, n, start=a, end=b, gamma=g, smin=0.9, smax=2.0, fps_out=fps)
            print(" ", line.split(": ", 1)[-1][:150])
            cap = cv2.VideoCapture(str(out))
            part = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                part.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_LANCZOS4))
            cap.release()                                    # or Windows cannot remove the temporary file
            frames += part[::-1] if back[i] else part
    return frames


def write(frames, target, fps):
    import subprocess
    h, w = frames[0].shape[:2]
    target.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                          str(target)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("take")
    ap.add_argument("parts", nargs="+", metavar="part")
    ap.add_argument("--out", help="write a candidate here instead of into the film (any length)")
    ap.add_argument("--size", default="1280x720", help="WxH of the result")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    size = tuple(int(v) for v in a.size.split("x"))
    dest = Path(a.out) if a.out else None
    s = None
    if dest is None:
        s = boardio.by_id().get(a.id)
        if s is None:
            sys.exit(f"no shot {a.id} on the board (a candidate for a shot that does not exist yet needs --out)")
        if boardio.is_picked(s):
            sys.exit(f"{a.id} is picked on the board: it is done, not rebuilt")
        need = round(s["song_out"] * fps) - round(s["song_in"] * fps)
        got = sum(parse_part(p)[2] for p in a.parts)
        if got != need:
            sys.exit(f"{a.id} is {need} frames on the board; the parts add up to {got}")
    frames = build(Path(a.take), a.parts, size, fps)
    target = dest or cfg.post / f"{a.id}.mp4"
    write(frames, target, fps)
    target.with_suffix(".actioncut.json").write_text(json.dumps({"take": str(a.take), "parts": a.parts}, indent=1),
                                                     encoding="utf-8")
    print(a.id, "->", target, len(frames), "frames")


if __name__ == "__main__":
    main()
