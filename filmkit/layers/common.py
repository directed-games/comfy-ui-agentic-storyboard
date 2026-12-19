"""Shared by the layer tools: clips in and out as lists of OpenCV (BGR) frames, a ComfyUI filename prefix that works
with or without a board, and the call to GPT image for a painted frame. Not a tool on its own.
"""
import subprocess
from pathlib import Path

import cv2

FPS = 24
SIZE = (1280, 720)


def frames(path, grey=False, start=0, n=None, size=None):
    """A clip as a list of BGR frames (or grey with grey=True), from frame `start`, at most `n`, resized to `size`."""
    cap = cv2.VideoCapture(str(path))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    while n is None or len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        if size is not None and (f.shape[1], f.shape[0]) != tuple(size):
            f = cv2.resize(f, tuple(size), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if grey else f)
    cap.release()
    return out


def write(path, fr, fps=FPS, grey=False, crf=12):
    """BGR (or grey) frames -> an H.264 mp4 without sound."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = fr[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray" if grey else "bgr24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", str(crf),
                          "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in fr:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def prefix(*parts):
    """A SaveImage/SaveVideo filename_prefix under the board's output folder, or under filmkit/ when no board is set
    (the file-in, file-out tools work without one)."""
    from filmkit import config
    try:
        return config.get().comfy_prefix(*parts)
    except SystemExit:
        return "/".join(["filmkit", *parts])


def gpt_image(out, what, refs, fmt=None):
    """One picture from GPT image through the Codex CLI (filmkit.frames.codex_image): out.png from the prompt and the
    reference pictures, in order ("reference image 1", "2", ...). Returns the finished process (stdout/stderr text).
    It is an OUTSIDE service: the prompt describes the picture only, never a name, the film or the director."""
    from filmkit import config
    args = [str(out), what, *[str(r) for r in refs]] + (["--format", fmt] if fmt else [])
    return config.run_tool("frames.codex_image", args, capture_output=True, text=True)
