"""H23: one OpenScene sensor_blobs tree, as links, over several partial copies.

This site's copies of navtrain's camera images are partial: navtrain ships only the frames it reads, and two
downloads hold different parts (checked 7 Dec on the 10% split: 82% of scenes have t - 0.5 s, t and t + 0.5 s
in the union, far fewer in either alone). DA-WAM's loader reads one root, so this writes
<out>/<log>/<camera>/<file> as a symlink to the first source that has it. Nothing is copied, no source is
written. Existing links are kept (resumable).

    python merge_blobs.py --logs <scene_filter.yaml> --out <root>/sensor_blobs/trainval \
        --source <copy 1> --source <copy 2> [--cameras CAM_F0 CAM_L0 CAM_R0 CAM_B0]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def log_names(path: Path) -> list[str]:
    """The log_names list of a navsim scene-filter YAML, read without a YAML dependency."""
    names, inside = [], False
    for line in path.read_text().splitlines():
        if line.startswith("log_names:"):
            inside = True
        elif inside and line.lstrip().startswith("- "):  # navtrain.yaml indents its items, navtrain_small does not
            names.append(line.lstrip()[2:].strip().strip("'\""))
        elif inside and line and not line.startswith(" "):
            break
    return names


def merge(logs: list[str], sources: list[Path], out: Path, cameras: list[str]) -> tuple[int, int]:
    made = kept = 0
    for log in logs:
        for cam in cameras:
            dest = out / log / cam
            dest.mkdir(parents=True, exist_ok=True)
            for src in sources:
                d = src / log / cam
                if not d.is_dir():
                    continue
                for name in os.listdir(d):
                    link = dest / name
                    if link.is_symlink() or link.exists():
                        kept += 1
                        continue
                    link.symlink_to(d / name)
                    made += 1
    return made, kept


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True, help="a scene-filter YAML whose log_names to merge")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, action="append", required=True, help="in priority order")
    ap.add_argument("--cameras", nargs="+", default=["CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"])
    a = ap.parse_args(argv)
    logs = log_names(a.logs)
    made, kept = merge(logs, a.source, a.out, a.cameras)
    print(f"{a.out}: {len(logs)} logs, {made} links made, {kept} already there")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
