"""Extra takes (take_extra.json) rendered one at a time beside a running render chain, without ever putting H3 on the
card while the chain has LTX there.

  python -m filmkit.takes.sidejobs <chain log> <NAME>:<seed> [<NAME>:<seed> ...]
  python -m filmkit.takes.sidejobs <chain log> shot:<ID>:<seed>     a board shot's own take (takes/take.py's beats),
                                                                    added to the board

A chain is any batch script that runs takes one after another and writes a log with one line per phase. Each side job
is queued behind whatever ComfyUI is doing (take.render_extra with behind=True) and waited for. Before each one the
chain's log is read: its last phase marker says which model the chain has loaded.
  a line starting "takes " / "person layers " / "h3 " / "extras "  (--h3)    H3  -> go
  a line starting "ltx "                                          (--ltx)   LTX -> wait until a --done line
Between an H3 phase and LTX the chain frees the card when the queue is empty and prints its "ltx" line a second later.
So a job is only sent while a chain job is in the queue (it then runs before that free), or after the queue has been
empty for a full minute with the log still on an H3 phase.

ONE SIDE JOB IN THE QUEUE AT A TIME, across every copy of this script. A chain take waits for an EMPTY queue before it
goes in (comfy.wait_turn), for at most 20 minutes, and then its whole run gives up. Two copies of this script each saw
the other's job as "a chain job in the queue" and kept the queue full for ten minutes while the chain's next take
waited. So every job sent from here is written to sidejobs.ids (work folder), and nothing is sent while one of those is
still queued or running: the queue then empties after each side job and the chain, which looks every 15 s, gets its
turn.
"""
import argparse
import re
import time
from pathlib import Path

from filmkit import boardio, comfy, config
from filmkit.takes import take


def phase(log, h3_re, ltx_re, done_re):
    last = "h3"
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        if ltx_re.match(line):
            last = "ltx"
        elif h3_re.match(line) or done_re.search(line):
            last = "h3"
    return last


def ids_file():
    return config.get().work / "sidejobs.ids"


def queued():
    """(jobs in the queue, how many of them are side jobs); (-1, 0) when ComfyUI does not answer."""
    try:
        q = comfy.api("/queue", timeout=60, tries=1)
        ids = [i[1] for i in q.get("queue_running", []) + q.get("queue_pending", [])]
        f = ids_file()
        mine = set(f.read_text().split()) if f.is_file() else set()
        return len(ids), sum(i in mine for i in ids)
    except Exception:
        return -1, 0


def clear_to_send(log, marks):
    empty_since = None
    while True:
        if phase(log, *marks) == "ltx":
            empty_since = None
            time.sleep(30)
            continue
        n, side = queued()
        if side:                                 # a side job is in there: the chain has not had its turn yet
            empty_since = None
            time.sleep(10)
            continue
        if n > 0:
            return
        if n == 0:
            empty_since = empty_since or time.time()
            if time.time() - empty_since > 60:
                return
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="the running chain's log file")
    ap.add_argument("jobs", nargs="+", help="NAME:seed (a take_extra.json job) or shot:<ID>:seed")
    ap.add_argument("--h3", default=r"^(takes |person layers |h3 |extras )",
                    help="regex: a line that starts an H3 phase")
    ap.add_argument("--ltx", default=r"^ltx ", help="regex: a line that starts an LTX phase")
    ap.add_argument("--done", default=r"alternates done|chain\S* done|\.stop: stopped",
                    help="regex: a line that ends the chain's LTX phase (or the chain)")
    config.add_args(ap)
    a = ap.parse_args()
    config.from_args(a)
    marks = (re.compile(a.h3), re.compile(a.ltx), re.compile(a.done))
    wants = [j.rsplit(":", 1) for j in a.jobs]
    queue = comfy.queue

    def noted(graph):                            # every job sent from here is written down (see ONE SIDE JOB above)
        pid = queue(graph)
        with ids_file().open("a") as f:
            f.write(pid + "\n")
        return pid
    comfy.queue = noted
    for name, seed in wants:
        seed = int(seed)
        if name.startswith("shot:"):
            sid = name[5:]
            sh = boardio.shot(sid)
            if boardio.is_picked(sh):
                print(sid, "is picked: never re-rendered", flush=True)
                continue
            clear_to_send(a.log, marks)
            try:
                print(time.strftime("%H:%M:%S"), sid, "->", take.render(sh, seed, behind=True), flush=True)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), sid, "FAILED:", str(e)[:300], flush=True)
            continue
        job = next((j for j in take.extra_jobs() if j["name"] == name and j.get("seed", 7) == seed), None)
        if not job:
            print(name, seed, "is not in take_extra.json", flush=True)
            continue
        clear_to_send(a.log, marks)
        try:
            print(time.strftime("%H:%M:%S"), take.render_extra(job, seed, behind=True), flush=True)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), name, "FAILED:", str(e)[:300], flush=True)
    print("side jobs done", time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
