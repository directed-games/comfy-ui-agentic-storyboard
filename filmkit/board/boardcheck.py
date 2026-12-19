"""Load the board the way every render tool does (with the app's check). Run it after any edit made by hand.

  python -m filmkit.board.boardcheck            exit 0 = the board is good

Why: one entry the check rejects (a take whose `workflow` is not a workflow name, a shot id that is not a string)
makes every render tool fail on its first line, and a whole night's batch falls through in minutes. The tools that
write the board (filmkit.boardio.edit) check it on load and on save; this is for edits made in an editor.
"""
import argparse

from filmkit import boardio, config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_args(ap)
    config.from_args(ap.parse_args())
    try:
        board, _ = boardio.load_checked()
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"THE BOARD FAILS ITS CHECK: {e}")
    print("board ok:", len(board["shots"]), "shots")


if __name__ == "__main__":
    main()
