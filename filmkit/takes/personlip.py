"""The layers of a layered shot (layers/persons.py) that speak or shout: the shot's own voice drives one person's
mouth, from the frame that holds only them. Rendered through the storyboard app's renderer (the H3 lipsync workflow,
config.graph_name("lipsync")) on the side board (<board>_side), so the director's board is not touched; the take is
copied to takes/extra/PL_<ID>_<layer>_s<seed>_<time>.mp4, where persons.py looks for it.

  python -m filmkit.takes.personlip <ID>[,<ID>] [--seed 7] [--layers name,name] [--again] [--dry]

A layer speaks when its entry in the persons config has "lip": true; its "beats" are the acting words. No lyric goes
into the prompt: the voice drives the mouth. The light sentence of the shot's motion prompt (from "The light:" on) is
kept, so every layer is lit the same way. A shot the board has as movement gets its voice cut from the vocal stem at
the shot's place in the song (audio/vocal/<ID>_vocal.wav). A layer that has a take is skipped unless --again. Waits
for an empty ComfyUI queue. --dry builds and binds the graph without rendering.
"""
import argparse
import datetime as dt
import shutil
import subprocess

from filmkit import boardio, comfy, config
from filmkit.takes import lip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layers", default="", help="only these layers (by name)")
    ap.add_argument("--again", action="store_true", help="render a layer that already has a take")
    ap.add_argument("--dry", action="store_true", help="build and check, do not render")
    config.add_args(ap)
    a = ap.parse_args()
    cfg = config.from_args(a)
    from filmkit.layers import persons as ps       # imported here: --help works without the layers tools
    flow = config.graph_name("lipsync")
    main_b = boardio.load_checked()[0]
    shots = boardio.by_id(main_b)
    only = set(a.layers.split(",")) - {""}
    plan = ps.shots()
    for sid in boardio.ids(a.ids):
        if sid not in plan:
            continue
        s = shots[sid]
        if boardio.is_picked(s):
            print(sid, "is picked: not rebuilt")
            continue
        light = s.get("motion_prompt", "")
        light = light[light.find("The light:"):] if "The light:" in light else ""
        for layer in plan[sid]["layers"]:
            if not layer.get("lip") or (only and layer["name"] not in only):
                continue
            frame = ps.frame_of(sid, layer)
            if not frame.is_file():
                print("layer", sid, layer["name"], "has no frame yet")
                continue
            if ps.take_of(sid, layer) and not a.again:
                print("layer", sid, layer["name"], "has a take: kept")
                continue
            lid = f"{sid}_{layer['name']}"
            shot = {k: s[k] for k in ("duration", "section", "location", "cam", "camera", "song_in", "song_out", "lane",
                                      "workflow_params", "audio") if k in s}
            shot.update(kind=boardio.SUNG, motion="dialogue", workflow=flow)
            shot.setdefault("workflow_params", dict(lip.DEFAULTS))
            if not shot.get("audio"):            # a shot the board has as movement: its voice, cut from the stem
                wav = cfg.vocal_dir / f"{sid}_vocal.wav"
                if not wav.is_file():
                    wav.parent.mkdir(parents=True, exist_ok=True)
                    t0, t1 = boardio.span(s)
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.4f}", "-t", f"{t1 - t0:.4f}",
                                    "-i", str(cfg.vocals), "-c:a", "pcm_s16le", str(wav)], check=True)
                shot["audio"] = cfg.rel(wav)
            shot.update(id=lid, status="frames", start_frame=cfg.rel(frame), action=layer["beats"],
                        characters=[], motion_prompt=layer["beats"] + lip.MOUTH + " " + light + ps.ALONE)
            side = lip.write_side(main_b, shot, "layers of " + str(main_b.get("title", cfg.board)))
            if a.dry:
                from storyboard import workflows as wf
                sbc = cfg.sb_config()
                entry = wf.load_manifest(sbc.workflows_dir)["workflows"][flow]
                g, _ = wf.bind_graph(entry, wf.load_graph(sbc.workflows_dir, entry), side["shots"][0], side,
                                     {"start_image": "x.png", "audio": "x.wav", "audio_seconds": 3.0,
                                      "audio_start": 0.0}, a.seed, params_override=None, prefix="dry")
                texts = [str(v) for n in g.values() for v in n.get("inputs", {}).values()
                         if isinstance(v, str) and len(v) > 200]
                print("layer", lid, "dry ok:", len(g), "nodes;", shot["audio"], "| prompt:",
                      (texts[0][:260] if texts else "?"))
                continue
            comfy.wait_idle()
            try:
                made = lip.render_side(lid, a.seed)
            except Exception as e:
                print("layer", lid, "FAILED:", str(e)[:400], flush=True)
                continue
            d = ps.extra_dir()
            d.mkdir(parents=True, exist_ok=True)
            dst = d / f"PL_{sid}_{layer['name']}_s{a.seed}_{dt.datetime.now():%Y%m%d_%H%M%S}.mp4"
            shutil.copyfile(made, dst)
            print("layer take:", dst.name, flush=True)


if __name__ == "__main__":
    main()
