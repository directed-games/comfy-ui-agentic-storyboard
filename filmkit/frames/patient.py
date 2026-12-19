"""Keep a batch of pictures alive when ComfyUI stops answering.

ComfyUI sometimes goes quiet for minutes (a text model loading, its asset scan), and the storyboard client waits at
most 60 s for each HTTP answer, so the batch dies with TimeoutError. The picture is still made and saved by the
graph's SaveImage node: after a timeout this waits for that file in ComfyUI's output folder (COMFY_OUTPUT) and returns
it. A graph ComfyUI refuses or fails is not a timeout and still raises.

    from storyboard import frames as fr
    from filmkit.frames import patient
    patient.patch(fr)

Not a tool on its own; frames/frames.py, frames/cast.py and frames/relight.py apply it.
"""
import time
from pathlib import Path

from filmkit import config


def patch(fr, wait=900):
    """Wrap storyboard.frames.Comfy.run_image once (a second call is a no-op)."""
    if getattr(fr.Comfy.run_image, "_patient", False):
        return
    run = fr.Comfy.run_image

    def run_image(self, graph):
        t0 = time.time()
        try:
            return run(self, graph)
        except OSError as e:        # TimeoutError and URLError are both OSError; a failed graph is not
            prefix = next(n["inputs"]["filename_prefix"] for n in graph.values() if n.get("class_type") == "SaveImage")
            folder, stem = (config.get().comfy_output / prefix).parent, Path(prefix).name
            print(f"  ComfyUI did not answer ({type(e).__name__}); waiting for {stem} in its output folder", flush=True)
            while time.time() - t0 < wait:
                new = [p for p in folder.glob(f"{stem}_*.png") if p.stat().st_mtime > t0 - 2]
                if new:
                    time.sleep(1.5)         # let ComfyUI finish writing it
                    return max(new, key=lambda p: p.stat().st_mtime).read_bytes(), round(time.time() - t0, 1)
                time.sleep(5)
            raise

    run_image._patient = True
    fr.Comfy.run_image = run_image
