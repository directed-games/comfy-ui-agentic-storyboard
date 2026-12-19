"""Extra takes: the jobs of take_extra.json (work folder) - layers of a composite, clean plates, figures to cut out,
candidates - rendered by name, and new jobs added to the file.

  python -m filmkit.takes.extras run <name>[:seed] [<name>[:seed] ...]   render these jobs, in the order given
  python -m filmkit.takes.extras add <jobs.json>                         append its jobs (those not already there)
  python -m filmkit.takes.extras list                                    the jobs and whether each has a take

A job is found by its name, and by its seed when two jobs share a name (the old room on seed 7, the new one on seed
11). The take goes to takes/extra/<name>_s<seed>_<time>.mp4; the board is not touched. takes/take.py runs every job
that has no take yet before its own shots. One render script at a time: do not start this while take.py, lip.py or
ltxtest.py is running.

take_extra.json is a list of jobs:
  {"name": "SHOT01_plate", "start": "<path from the root to the start frame>", "secs": 4.4, "beats": "<what happens>",
   "loras": ["file.safetensors=0.6"], "sound": "Footsteps.", "seed": 7, "size": [640, 360],
   "guides": [["<picture>", 0.7], ["<picture>", 1.9]]}
loras, sound, seed (default 7), size (default: the largest that fits the card) and guides (keyframes anchored at
seconds) are optional.
"""
import argparse
import json
from pathlib import Path

from filmkit import config
from filmkit.takes import take


def run(names):
    jobs = take.extra_jobs()
    for arg in names:
        name, _, seed = arg.partition(":")
        hit = [j for j in jobs if j["name"] == name and (not seed or j.get("seed", 7) == int(seed))]
        if not hit:
            print("no job", arg, flush=True)
            continue
        j = hit[-1]
        try:
            out = take.render_extra(j, j.get("seed", 7))
            print("extra", name, "->", out, flush=True)
        except Exception as e:                            # a refused graph must not end the batch
            print("extra", name, "FAILED:", str(e)[:400], flush=True)


def add(path):
    f = take.extra_file()
    ex = take.extra_jobs()
    have = {j["name"] for j in ex}
    new = [j for j in json.loads(Path(path).read_text(encoding="utf-8")) if j["name"] not in have]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(ex + new, indent=1, ensure_ascii=False), encoding="utf-8")
    print("added", [j["name"] for j in new])


def show():
    d = config.get().extra_takes
    for j in take.extra_jobs():
        seed = j.get("seed", 7)
        made = sorted(d.glob(f"{j['name']}_s{seed}_*.mp4"))
        print(f"{j['name']:28} s{seed:<4} {j['secs']:5.2f}s  {made[-1].name if made else '(no take yet)'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "add", "list"])
    ap.add_argument("args", nargs="*", help="run: job names [name:seed]; add: one jobs file")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    if a.cmd == "run":
        run(a.args)
    elif a.cmd == "add":
        if len(a.args) != 1:
            ap.error("add takes one jobs file")
        add(a.args[0])
    else:
        show()


if __name__ == "__main__":
    main()
