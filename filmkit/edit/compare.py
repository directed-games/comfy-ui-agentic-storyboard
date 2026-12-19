"""Takes of one lipsync shot side by side, each cut the way the film cuts it (from its lead-in, the shot's length),
labelled, over the song itself at that moment - so the mouth is judged against what the audience will hear.

  python -m filmkit.edit.compare <ID> <out.mp4> <label>=<take.mp4> [<label>=<take.mp4> ...] [--pad 0.4]

Up to four takes: one row of two, or a 2x2 grid. A take's lead-in is read from its .json beside it (params.lead_in);
a file with no .json (a detail pass) gives its lead as <label>=<take.mp4>@0.6. --pad plays this much of the song before
and after the line, the picture held, so the start and end of the line can be seen.
"""
import argparse
import json
import subprocess
from pathlib import Path

from filmkit import boardio, config

CW, CH = 640, 360


def compare(sid, out, takes, pad=0.4):
    """Write the side-by-side of `takes` (["label=path[@lead]", ...]) for shot `sid` to `out`."""
    cfg = config.get()
    s = boardio.shot(sid)
    dur = float(s["song_out"]) - float(s["song_in"])
    ins, chains = [], []
    for k, spec in enumerate(takes):
        label, _, path = spec.partition("=")
        path, _, lead = path.partition("@")
        p = Path(path)
        if not lead:
            j = p.with_suffix(".json")
            meta = json.loads(j.read_text(encoding="utf-8")) if j.is_file() else {}
            lead = (meta.get("params") or {}).get("lead_in", 0)
        lead = float(lead or 0)
        # the picture from (lead - pad), the line's length plus the pads; frames before the take's start are held
        start = lead - pad
        pre = max(0.0, -start)
        ins += ["-ss", f"{max(0.0, start):.3f}", "-t", f"{dur + 2 * pad - pre:.3f}", "-i", str(p)]
        txt = label.replace(":", "\\:").replace("'", "")
        chains.append(f"[{k}:v]scale={CW}:{CH}:force_original_aspect_ratio=decrease,pad={CW}:{CH}:(ow-iw)/2:(oh-ih)/2,"
                      f"setsar=1,fps={cfg.fps},tpad=start_mode=clone:start_duration={pre:.3f}:stop_mode=clone:"
                      f"stop_duration=1,trim=duration={dur + 2 * pad:.3f},drawbox=x=0:y=0:w=iw:h=30:color=black@0.6:"
                      f"t=fill,drawtext=text='{txt}':x=10:y=7:fontsize=18:fontcolor=white[v{k}]")
    n = len(takes)
    if n <= 2:
        grid = "".join(f"[v{k}]" for k in range(n)) + f"hstack=inputs={n}[g]" if n == 2 else "[v0]copy[g]"
    else:
        while n < 4:
            chains.append(f"color=black:s={CW}x{CH}:r={cfg.fps}:d={dur + 2 * pad:.3f}[v{n}]")
            n += 1
        grid = "[v0][v1]hstack[t];[v2][v3]hstack[b];[t][b]vstack[g]"
    k = len(takes)
    ins += ["-ss", f"{float(s['song_in']) - pad:.3f}", "-t", f"{dur + 2 * pad:.3f}", "-i", str(cfg.song)]
    fc = ";".join(chains) + ";" + grid
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", fc, "-map", "[g]", "-map", f"{k}:a",
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    str(out)], check=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("out")
    ap.add_argument("takes", nargs="+", help="<label>=<take.mp4>[@lead-in seconds], up to four")
    ap.add_argument("--pad", type=float, default=0.4)
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    print("compare:", compare(a.id, a.out, a.takes[:4], a.pad))


if __name__ == "__main__":
    main()
