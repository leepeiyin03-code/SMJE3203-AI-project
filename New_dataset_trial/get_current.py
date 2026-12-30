"""Save the 12 motor current signals of every cycle, reading only the start of each raw file.

    python get_current.py        (safe to stop and run again)
"""
import sys
import threading
import time
from pathlib import Path

import numpy as np

from remote_zip import open_zip

OUTPUT = Path(__file__).resolve().parent / "data" / "current"
FIRST, SIGNALS = 9, 12  # column of the current timestamps, then the 12 signals


def read_current(archive, member):
    """Rows until the current columns run out. Vibration columns are skipped."""
    rows, rest = [], b""
    with archive.open(member) as source:
        names = None
        while True:
            chunk = source.read(1 << 20)
            lines = (rest + chunk).split(b"\n")
            rest = lines.pop() if chunk else b""
            for line in lines:
                cells = line.strip().split(b",")
                if names is None:
                    names = [c.decode() for c in cells]
                    if not all(n.startswith("Current - ") for n in names[FIRST + 1:FIRST + 1 + SIGNALS]) or len(names) != 22:
                        raise ValueError(f"Unexpected columns in {member.filename}")
                    continue
                if len(cells) < 22 or not cells[FIRST]:
                    return names[FIRST + 1:], np.array(rows, dtype=float)
                rows.append([float(c) for c in cells[FIRST:FIRST + 1 + SIGNALS]])
            if not chunk:
                return names[FIRST + 1:], np.array(rows, dtype=float)


def work(members, lock, state):
    archive, remote = open_zip(block=2_500_000)
    while True:
        with lock:
            if not members:
                state["bytes"] += remote.fetched
                return
            member = members.pop()
        path = OUTPUT / (Path(member.filename).stem + ".npz")
        try:
            names, rows = read_current(archive, member)
            if len(rows) < 1000 or not np.allclose(np.diff(rows[:, 0]), 2, atol=0.01) or not np.isfinite(rows).all():
                raise ValueError(f"{len(rows)} rows, or uneven timing")
            partial = path.with_suffix(".part.npz")
            np.savez_compressed(partial, names=names, current=rows[:, 1:].astype(np.float32))
            partial.replace(path)
            with lock:
                state["done"] += 1
                if state["done"] % 100 == 0:
                    print(state["done"], "files,", round(time.time() - state["start"]), "s", flush=True)
        except Exception as error:
            with lock:
                state["failed"].append(f"{member.filename}: {error}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive, _ = open_zip()
    members = [m for m in archive.infolist() if m.filename.endswith(".csv") and not (OUTPUT / (Path(m.filename).stem + ".npz")).exists()]
    print(len(members), "files to get", flush=True)
    lock, state = threading.Lock(), {"done": 0, "failed": [], "bytes": 0, "start": time.time()}
    threads = [threading.Thread(target=work, args=(members, lock, state)) for _ in range(6)]
    [t.start() for t in threads]; [t.join() for t in threads]
    print("saved", state["done"], "| downloaded GB", round(state["bytes"] / 1e9, 2), "| failed", len(state["failed"]), *state["failed"][:8], sep="\n")
    return bool(state["failed"])


if __name__ == "__main__":
    sys.exit(main())
