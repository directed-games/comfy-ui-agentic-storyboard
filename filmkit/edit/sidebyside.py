"""Candidates for one shot side by side in one clip on the board, each labelled in plain words. The director picks by
eye: show candidates side by side and labelled, never as take numbers to look up.

  python -m filmkit.edit.sidebyside <ID> "<label>=<clip>[@seconds]" "<label>=<clip>[@seconds]" ... [--times 3]
                                    [--span <last ID>] [--reopened]

--span: the comparison runs from this shot to the end of <last ID> (an approach for a run of shots, judged as one
idea, with that stretch of the song); each clip must hold the whole run. It is listed on the first shot.

Each clip is cut to the shot's length from @seconds (default 0) and shown in its own panel (two across; a third and
fourth go underneath) with a letter and its label. The clip plays --times in a row with the shot's part of the song,
so it can be watched without scrubbing. It is listed on the shot as a take of kind "compare" (takes/compare/); the
shot's pick and status are not touched, an older comparison of the shot is replaced, and a picked shot is left alone -
unless --reopened is given: only for an approved shot that a note of the director's own has reopened; it adds the
comparison and nothing else, the pick and the status stay theirs.
"""
import argparse
import subprocess
import sys
import time

import cv2
import numpy as np

from filmkit import boardio, config

PW, PH = 960, 540


def panel(clip, at, n, letter, label, fps):
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(at * fps))
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (PW, PH), interpolation=cv2.INTER_AREA)
        cv2.rectangle(f, (0, 0), (PW, 44), (0, 0, 0), -1)
        cv2.putText(f, f"{letter}  {label}", (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 225, 255), 2, cv2.LINE_AA)
        out.append(f)
    cap.release()
    if not out:
        sys.exit(f"nothing to read in {clip} from {at} s")
    return out + [out[-1]] * (n - len(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("items", nargs="+", help='"<label>=<clip>[@seconds]", up to four')
    ap.add_argument("--times", type=int, default=3, help="how many times the clip plays in a row")
    ap.add_argument("--span", help="the last shot of a run judged as one idea")
    ap.add_argument("--reopened", action="store_true",
                    help="the director's own note reopened this approved shot (say which note when using it)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    fps = cfg.fps
    items = [x for x in a.items if "=" in x][:4]
    s = boardio.shot(a.id)
    if boardio.is_picked(s) and not a.reopened:
        sys.exit(f"{a.id} is picked: left alone")
    n = round(s["song_out"] * fps) - round(s["song_in"] * fps)
    if a.span:                                # a run of shots judged as one idea: from this shot to the end of that one
        n = round(boardio.shot(a.span)["song_out"] * fps) - round(s["song_in"] * fps)
    panels, labels = [], []
    for k, it in enumerate(items):
        label, clip = it.split("=", 1)
        clip, at = clip.rsplit("@", 1) if "@" in clip else (clip, "0")
        letter = "ABCD"[k]
        panels.append(panel(clip, float(at), n, letter, label, fps))
        labels.append(f"{letter} = {label}")
    while len(panels) % 2:
        panels.append([np.zeros((PH, PW, 3), np.uint8)] * n)
    rows = [[np.hstack([panels[k][i], panels[k + 1][i]]) for i in range(n)] for k in range(0, len(panels), 2)]
    frames = [np.vstack([r[i] for r in rows]) for i in range(n)]
    h, w = frames[0].shape[:2]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dst = cfg.takes / "compare" / f"{a.id}_compare_{stamp}.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    rel = cfg.rel(dst)
    tmp = dst.with_name(dst.stem + "_v.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r",
                          str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(tmp)],
                         stdin=subprocess.PIPE)
    for _ in range(a.times):
        for f in frames:
            p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    dur = n / fps
    # the shot's piece of the song, cut out first and then repeated: looping the song input itself with a length on
    # it gave one pass of sound, and -shortest then cut the picture to one pass as well (the clip played once)
    seg = tmp.with_suffix(".wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s['song_in']:.4f}", "-t", f"{dur:.4f}", "-i",
                    str(cfg.song), str(seg)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-stream_loop", str(a.times - 1), "-i", str(seg),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{dur * a.times:.4f}", str(dst)], check=True)
    tmp.unlink(missing_ok=True)
    seg.unlink(missing_ok=True)
    gone = []

    def add(b):                                       # on a fresh read: the director may be clicking on the board
        for x in b["shots"]:
            if x["id"] == a.id and (not boardio.is_picked(x) or a.reopened):
                takes = x.setdefault("takes", [])
                for t in [t for t in takes if t.get("kind") == "compare"]:
                    takes.remove(t)
                    gone.append(t["path"])
                takes.append({"path": rel, "label": "COMPARE, pick by eye: " + "; ".join(labels), "kind": "compare",
                              "created": time.strftime("%Y-%m-%d %H:%M")})
    boardio.edit(add)
    for g in gone:
        if g != rel:
            cfg.at_root(g).unlink(missing_ok=True)
    print(a.id, "->", dst.name, "|", "; ".join(labels))


if __name__ == "__main__":
    main()
