"""Stage dawam-next-index (H22): each NAVSIM frame's token -> the token of the frame 0.5 s
later in the same log.

H22's future target is the frozen WA-JEPA tokens of the next sample, read from the token cache
dump-tokens already wrote (the dawam overlay's planning/training/dataset.py, through
DAWAM_NEXT_INDEX). No new encoding is needed; this file only says which cached sample is "0.5 s
later". Navtrain is filtered, so some next frames are not in the cache; the loader marks those
invalid (checked on 57 cached samples, 7 Dec: 47 had their next sample cached).

A pair is kept only when the two timestamps are 0.5 s apart (within --tolerance), because NAVSIM's
logs can skip a frame and a frame index is not a time. Logs are read as navsim stores them: a
pickled list of frame dicts with "token" and "timestamp" (microseconds).

    python -m gallops.drivejepa_wajepa.next_index --logs <navsim_logs/trainval> --out <index.json>
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from gallops.compat import zip_strict

STEP_US = 500_000


def pairs(frames: list[dict], tolerance_us: int) -> dict[str, str]:
    out = {}
    for a, b in zip_strict(frames[:-1], frames[1:]):
        if abs(int(b["timestamp"]) - int(a["timestamp"]) - STEP_US) <= tolerance_us:
            out[a["token"]] = b["token"]
    return out


def build(logs: Path, tolerance_us: int = 50_000) -> tuple[dict[str, str], int]:
    index: dict[str, str] = {}
    frames = 0
    for log in sorted(logs.glob("*.pkl")):
        with open(log, "rb") as f:
            fr = pickle.load(f)
        frames += len(fr)
        index.update(pairs(fr, tolerance_us))
    return index, frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True, help="navsim_logs/trainval")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tolerance-ms", type=int, default=50)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing: {a.out} exists")
    index, frames = build(a.logs, a.tolerance_ms * 1000)
    if not index:
        raise SystemExit(f"no frame pairs found under {a.logs}")
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(json.dumps(index))
    tmp.rename(a.out)
    print(f"{a.out}: {len(index)} pairs from {frames} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
