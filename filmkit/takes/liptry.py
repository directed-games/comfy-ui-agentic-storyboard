"""A lipsync take of ANY sung shot, approved ones included, that does not touch the director's board.

  python -m filmkit.takes.liptry <ID>[,<ID>] [--seed 7] [--frame <picture>] [--swap "old words=>new words"]
                                 [--tag name] [--dry] [--voice <wav under the root> --lead 0 --read-from 0.6]
                                 [--prompt "<whole prompt>"] [--workflow dialogue-ltx25distilled] [--free]
                                 [--end <picture>]

takes/lip.py renders through the board, and a render there puts the shot back to `rendered` and replaces its pick: it
must never be run on an approved shot. This one copies the shot to the side board (<board>_side, as personlip.py
does), renders it there and copies the take to takes/extra/LT_<ID>[_<tag>]_s<seed>_<time>.mp4. Use it for
  - an approved shot that a note has reopened ("the face is a bit off here"): the new take is shown beside the
    approved one (edit/sidebyside.py) and the pick stays;
  - trying another start frame (--frame: any size, it is fitted to the lipsync size here) or other acting words
    (--swap replaces part of the shot's motion prompt for this take only; never put the lyric in it).

The voice is the shot's own voice file. When that file runs on past the cut (audio/voxrun.py), the workflow's silent
tail is set to 0 so the take is no longer than before and the model never hears the voice stop inside the shot.
Then layers/layers.py can build the shot from the take over its background.

--workflow  the lipsync workflow. Default: config.graph_name("lipsync") (dialogue-h3: H3 draws better teeth). LTX 2.5
            draws better expression: to mend an LTX 2.5 take without changing its look, give that workflow
            (config.graph_name("ltx_lipsync")) and the take is rendered with the settings of the shot's own newest
            take of that workflow (its negative prompt).
--free      unload the card first, once the queue is empty: REQUIRED on the first job after the other model ran
            (H3 and LTX never sit on the card together).
--end       a picture the take must END on (H3's last_frame; the H3 workflow only). The take is then sized so its
            last frame is the shot's last frame: the lead-in grows to fill H3's 17k+5 grid and the voice is cut at the
            shot's end, so the cut reads from the lead-in to the take's end. Made for a camera move that must land on
            the next shot's first frame.
"""
import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image

from filmkit import boardio, comfy, config
from filmkit.takes import lip


def wire_last_frame():
    """dialogue-h3 leaves H3's `last_frame` open. The app uploads a shot's end_frame as assets['end_image'] for any
    workflow; this hands it to the H3 video node (a LoadImage titled in_end_image wired into last_frame)."""
    from storyboard import render as rd
    if getattr(rd.wf.bind_graph, "_wired", False):
        return
    orig = rd.wf.bind_graph

    def bind(wf_entry, graph, shot, board, assets, seed, *args, **kw):
        g, outs = orig(wf_entry, graph, shot, board, assets, seed, *args, **kw)
        img = (assets or {}).get("end_image")
        if img and shot.get("end_frame"):
            for nid, node in list(g.items()):
                if node.get("class_type") == "MiniMaxH3ImageToVideo" and "last_frame" not in node.get("inputs", {}):
                    g["9001"] = {"class_type": "LoadImage", "inputs": {"image": img},
                                 "_meta": {"title": "in_end_image"}}
                    node["inputs"]["last_frame"] = ["9001", 0]
                    print("  end frame wired into H3's last_frame", flush=True)
        return g, outs
    bind._wired = True
    rd.wf.bind_graph = bind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--frame", default="", help="another start picture (fitted to the lipsync size)")
    ap.add_argument("--swap", action="append", default=[], help="'old words=>new words' in the motion prompt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry", action="store_true", help="write the side board and print the plan, render nothing")
    ap.add_argument("--workflow", default="", help="default: the lipsync role (dialogue-h3)")
    ap.add_argument("--free", action="store_true", help="unload the card first, once the queue is empty")
    ap.add_argument("--voice", default="", help="a voice file under the root, for a shot that has none (or to start "
                                                "the voice EARLIER than the cut: see --lead)")
    ap.add_argument("--lead", type=float, default=None,
                    help="seconds of silence the workflow puts before the voice. 0 when the --voice file itself starts "
                         "before the cut (the json then says where the shot starts in the take: read_from)")
    ap.add_argument("--read-from", type=float, default=None)
    ap.add_argument("--prompt", default="", help="the whole acting prompt, for a shot whose own is not a lipsync one")
    ap.add_argument("--end", default="", help="a picture the take must END on (H3 workflow only)")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    h3_flow = config.graph_name("lipsync")
    flow = a.workflow or h3_flow
    main_b = boardio.load_checked()[0]
    shots = boardio.by_id(main_b)
    try_dir = cfg.shoot / "liptry"
    for sid in boardio.ids(a.ids):
        s = shots[sid]
        audio = a.voice or s.get("audio")
        if not audio or (not boardio.is_sung(s) and not a.voice):
            print(sid, "skipped: not a sung shot with a voice file (give --voice and --prompt)")
            continue
        with wave.open(str(cfg.at_root(audio))) as w:
            voice = w.getnframes() / w.getframerate()
        wp = dict(s.get("workflow_params") or {})
        if flow != h3_flow:
            same = [t for t in s.get("takes", []) if t.get("workflow") == flow and t.get("params")]
            if same:
                wp = dict(same[-1]["params"])
        for k, v in lip.DEFAULTS.items():
            wp.setdefault(k, v)
        if a.lead is not None:
            wp["lead_in"] = a.lead
        read_from = a.read_from if a.read_from is not None else wp["lead_in"]
        song_in, song_out = boardio.span(s)
        runs_on = voice > (song_out - song_in) + 0.05
        if runs_on:
            wp["tail"] = 0.0
        if a.end:
            if flow != h3_flow:
                sys.exit("--end is wired for the H3 lipsync workflow (H3's last_frame) only")
            shot_fr = round(song_out * 24) - round(song_in * 24)
            grid = lip.frames_for((shot_fr + round(wp["lead_in"] * 24)) / 24)
            lead_fr = grid - shot_fr
            cut_s = shot_fr / 24 - 0.004                                  # a hair short, so the grid does not step up
            if voice < cut_s:
                sys.exit(f"{sid}: the voice ({voice:.2f} s) ends before the shot ({shot_fr / 24:.2f} s)")
            try_dir.mkdir(parents=True, exist_ok=True)
            cut_voice = try_dir / f"{sid}_voice_to_cut.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cfg.at_root(audio)), "-t", f"{cut_s:.4f}",
                            str(cut_voice)], check=True)
            audio = cfg.rel(cut_voice)
            voice = cut_s
            wp["lead_in"] = lead_fr / 24
            wp["tail"] = 0.0
            read_from = lead_fr / 24
        nsec = wp["lead_in"] + voice + wp["tail"]
        src = Path(a.frame) if a.frame else cfg.at_root(s["start_frame"])
        if not src.is_file():
            print(sid, "no frame:", src)
            continue
        frame, size, nfr = lip.fitted(src, nsec, f"{sid}_{a.tag or src.stem[-24:]}")
        end = None
        if a.end:
            w, h = size
            try_dir.mkdir(parents=True, exist_ok=True)
            end = try_dir / f"{sid}_{a.tag or 'end'}_end{w}.png"
            lip.crop_to(Image.open(a.end).convert("RGB"), w, h).save(end)
            if nfr != round((wp["lead_in"] + voice) * 24 + 0.5):
                print(f"  note: {nfr} frames for {wp['lead_in'] + voice:.3f} s; the end picture is the take's frame "
                      f"{nfr - 1}")
        prompt = a.prompt or s.get("motion_prompt", "")
        for sw in a.swap:
            old, _, new = sw.partition("=>")
            if old not in prompt:
                sys.exit(f"{sid}: --swap text not in the motion prompt: {old[:80]!r}")
            prompt = prompt.replace(old, new)
        lid = f"LT_{sid}"
        shot = {k: s[k] for k in ("duration", "section", "location", "cam", "camera", "song_in", "song_out", "lane")
                if k in s}
        shot["audio"] = audio
        shot.update(id=lid, kind=boardio.SUNG, motion="dialogue", workflow=flow, status="frames", workflow_params=wp,
                    start_frame=cfg.rel(frame), action=s.get("action", ""), characters=[], motion_prompt=prompt)
        if end:
            shot["end_frame"] = cfg.rel(end)
        lip.write_side(main_b, shot, "lipsync tries of " + str(main_b.get("title", cfg.board)))
        print(f"{sid}: {size[0]}x{size[1]} x {nfr} frames ({size[0] * size[1] * nfr / 1e6:.0f}M), voice {voice:.2f} s"
              f"{' (runs on past the cut, tail 0)' if runs_on else ''}, frame {frame.name}", flush=True)
        if a.dry:
            print("  prompt:", prompt[:300])
            continue
        comfy.wait_idle()
        if a.free:
            comfy.free_when_idle()
            a.free = False
        if end:
            wire_last_frame()
        try:
            made = lip.render_side(lid, a.seed)
        except Exception as e:
            print(sid, "FAILED:", str(e)[:400], flush=True)
            continue
        cfg.extra_takes.mkdir(parents=True, exist_ok=True)
        tag = f"_{a.tag}" if a.tag else ""
        dst = cfg.extra_takes / f"LT_{sid}{tag}_s{a.seed}_{dt.datetime.now():%Y%m%d_%H%M%S}.mp4"
        shutil.copyfile(made, dst)
        dst.with_suffix(".json").write_text(json.dumps({
            "shot": sid, "seed": a.seed, "frame": str(frame), "end": str(end or ""), "lead_in": wp["lead_in"],
            "tail": wp["tail"], "voice_s": round(voice, 3), "voice": audio, "read_from": read_from, "prompt": prompt,
            "workflow": flow}, indent=1), encoding="utf-8")
        print("try take:", dst.name, flush=True)


if __name__ == "__main__":
    main()
