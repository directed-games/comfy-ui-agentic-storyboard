"""The board as the tools read it, and the one safe way they write it.

Reads are plain JSON (a fresh read every time: the director edits the same file in the browser). Writes go through
the storyboard app's own load/save (`storyboard.board`), which checks the board, keeps a history copy and writes
atomically; `edit()` re-reads right before it saves, so an edit is never made on a stale copy.

Board fields the toolkit reads besides the app's own (all optional; unknown keys are kept by the app):
  shot.song_in, shot.song_out   where the shot sits in the song, in seconds (the edit's cut points)
  shot.kind                     "LS" for a sung / lipsync shot, "POST" for a shot made in the edit
  shot.source_take              the take the edit builds from (set by takes/choose.py and takes/addtake.py)
  shot.pick                     the director's pick on the board
  shot.takes[].kind == "edit"   the shot as it is in the film, put on the board by board/boardsync.py: a result,
                                never a source
  shot.takes[].params.lead_in   seconds of handle before the shot's first frame in a lipsync take
  shot.takes[].params.retime    the playback speed the edit uses for an action take
"""
import json

from filmkit import config

SUNG = "LS"
MADE_IN_EDIT = "POST"


def read():
    """The board as it is on disk now."""
    return json.loads(config.get().board_file.read_text(encoding="utf-8"))


def shots(board=None):
    return (board or read())["shots"]


def by_id(board=None):
    return {s["id"]: s for s in shots(board)}


def shot(sid, board=None):
    s = by_id(board).get(sid)
    if s is None:
        raise SystemExit(f"{sid}: no such shot on the board")
    return s


def ids(arg):
    """'A,B C' -> ['A', 'B', 'C'] (shot ids as given on a command line, comma or space separated)."""
    if isinstance(arg, (list, tuple)):
        arg = ",".join(arg)
    return [x for x in str(arg or "").replace(" ", ",").split(",") if x]


def is_sung(s):
    return s.get("kind") == SUNG


def is_picked(s):
    """`picked` is the director's word for done: a picked shot is never changed or re-rendered."""
    return s.get("status") == "picked"


def span(s):
    """(song_in, song_out) of a shot, in song seconds."""
    return float(s["song_in"]), float(s["song_out"])


def is_edit(t):
    return t.get("kind") == "edit"


def source_take(s):
    """The take entry a shot is built from: its `source_take` if set, else its pick, else its newest take; edit takes
    are never it. None when the shot has no take."""
    takes = [t for t in s.get("takes") or [] if not is_edit(t)]
    for key in ("source_take", "pick"):
        hit = [t for t in takes if s.get(key) and (t["path"] == s[key] or t["path"].endswith(str(s[key])))]
        if hit:
            return hit[-1]
    return takes[-1] if takes else None


def load_checked():
    """(board, version) through the app's loader, with its check."""
    from storyboard import board as bd
    cfg = config.get()
    return bd.load(cfg.sb_config(), cfg.board, check=True)


def save(board):
    from storyboard import board as bd
    cfg = config.get()
    return bd.save(cfg.sb_config(), cfg.board, board)


def edit(fn):
    """Load the board fresh, let fn(board) change it, save it (history copy, atomic). Returns fn's result."""
    board, _ = load_checked()
    result = fn(board)
    save(board)
    return result


def check():
    """Load the board the way the render tools do (with its check): exit 0 when it is good."""
    try:
        load_checked()
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"the board does not load: {e}")
    return True
