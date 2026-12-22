"""Draw the ladder's report split, per benchmark: the scenes no rung may read.

    python experiments/H24_report_split/scripts/draw_report_split.py \
        --paddock <paddock checkout> --alpasim <alpasim checkout> \
        --navsim-run <full navtest run dir> --nuscenes-run <full nuScenes val run dir> \
        --b2d-routes <Bench2Drive>/leaderboard/data/bench2drive220.xml

Writes experiments/H24_report_split/report_split/<bench>.txt (one id a line, sorted) and
summary.json beside them. Run once, on 2026-12-17, with SEED; never re-drawn to make a
result look better (paddock's rule for gate subsets, tools/gate_subsets.py).

The gate subsets are balanced across groups on purpose, so a rare right turn at speed is
as present as straight driving: right for finding what broke, wrong for a headline. The
report split estimates the full benchmark, so it is a simple random draw from what the
gate and every earlier record have not read:

- alpasim: SIZE["alpasim"] scenes of `public_2601`, less every scene a record drove
  (H20's 30, H17's 50 and its replacements, the gate's 10, GC05's trial scenes), the
  30-scene list paddock drives, and any scene in a --spent file. GC05 already kept the
  whole suite out of training (08_scorer_diagnosis, "exam overlap"); H27 and H28 must
  keep doing so.
- navsim: every navtest scenario outside the gate's 1018. The scorer compares each
  scenario with the next scored one in its log, so the list is run whole, never cut.
  A rule, so no list is stored: summary.json keeps its count and sha256.
- nuscenes: every scored val keyframe outside the gate's 1000; stored the same way.
- bench2drive: SIZE["bench2drive"] routes outside the gate's 7.
- kitscenes: the gate is all 223 keyframes, so nothing is left over. Half of the 186
  `val` keyframes, drawn by scene, become the report half; the gate must then decide on
  the other half, which is a change on paddock's side (recorded, not made here).
- neuroncap: nothing to draw. The gate reads run 0 of 15 pairs; runs 1-10 of all 20
  official pairs are the report split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

SEED = 20261217
SIZE = {"alpasim": 120, "bench2drive": 40}
#: AlpaSim scenes the ladder may choose on, drawn beside the report split: MDE about 0.14.
SELECT_ALPASIM = 60
#: Replacements kept, in order, for AlpaSim scenes that cannot run.
SPARE_ALPASIM = 40
HERE = Path(__file__).resolve().parents[1]
EXPERIMENTS = HERE.parent


def gate_ids(paddock: Path, bench: str) -> set[str]:
    data = tomllib.loads((paddock / "tools/gate_smoke" / f"{bench}.toml").read_text())
    return {i for ids in data.get("strata", {}).values() for i in ids}


def driven_alpasim_prefixes(extra: list[Path]) -> set[str]:
    """8-hex prefixes of every AlpaSim scene a record drove: each `drives/<scene>` folder and
    each scene list (`*scenes*.txt`) under experiments/, plus any --spent file.

    Not every file that names a scene: GC05's training exclusion lists name all 913 of
    `public_2601` because they kept the suite out of training, not because they drove it."""
    found: set[str] = set()
    pat = re.compile(r"\b[0-9a-f]{8}\b")
    for d in EXPERIMENTS.rglob("drives"):
        found |= {p.name[:8] for p in d.rglob("*") if p.is_dir() and re.fullmatch(r"[0-9a-f]{8}", p.name[:8])}
    for f in [*EXPERIMENTS.rglob("*scenes*.txt"), *extra]:
        if HERE / "report_split" not in f.parents:
            found |= set(pat.findall(f.read_text(errors="ignore")))
    return found


def draw_alpasim(
    alpasim: Path, paddock: Path, extra: list[Path], rng: random.Random
) -> tuple[list[str], dict]:
    suite = [
        r["scene_id"]
        for r in csv.DictReader((alpasim / "data/scenes/sim_suites.csv").open())
        if r["test_suite_id"] == "public_2601"
    ]
    named = driven_alpasim_prefixes(extra)
    played = {
        r["scene_id"]
        for r in csv.DictReader(
            (paddock / "src/paddock/adapters/benchmarks/alpasim/scenes/public_2601_30scenes_26p01.csv").open()
        )
    }
    spent = {s for s in suite if s.split("-")[1] in named} | played | gate_ids(paddock, "alpasim")
    pool = sorted(set(suite) - spent)
    # One seeded order: the first SIZE are the report split, the next SELECT the ladder's
    # AlpaSim selection set, the rest the order replacements come in, so a scene that cannot
    # run (not downloadable, the wizard cannot find it) is swapped for the next unused one in
    # line, never for a scene someone chose. The gate's 10 scenes detect only about 0.34
    # (tables/alpasim_noise.json), so a rung that must choose on AlpaSim needs more scenes,
    # and they cannot be the report split's.
    order = pool[:]
    rng.shuffle(order)
    n, k = SIZE["alpasim"], SELECT_ALPASIM
    pick = sorted(order[:n])
    for name, ids in (
        ("alpasim_selection.txt", sorted(order[n : n + k])),
        ("alpasim_replacement_order.txt", order[n + k : n + k + SPARE_ALPASIM]),
    ):
        (HERE / "report_split" / name).write_text("".join(i + "\n" for i in ids))
    return pick, {
        "suite": len(suite),
        "spent": len(spent & set(suite)),
        "pool": len(pool),
        "drawn": len(pick),
        "selection": k,
    }


def draw_whole_rest(samples: Path, gate: set[str], key) -> tuple[None, dict]:
    """Everything outside the gate: a rule, not a draw, so no list is stored. The count and
    the sha256 of the sorted ids let anyone check they computed the same set."""
    ids = [key(json.loads(line)) for line in samples.open()]
    rest = sorted(set(ids) - gate)
    digest = hashlib.sha256("".join(i + "\n" for i in rest).encode()).hexdigest()
    return None, {
        "benchmark": len(set(ids)),
        "gate": len(gate & set(ids)),
        "report": len(rest),
        "sha256": digest,
    }


def draw_b2d(xml: Path, paddock: Path, rng: random.Random) -> tuple[list[str], dict]:
    routes = sorted(r.get("id") for r in ET.parse(xml).getroot().iter("route"))
    gate = gate_ids(paddock, "bench2drive")
    pool = [r for r in routes if r not in gate]
    pick = sorted(rng.sample(pool, SIZE["bench2drive"]), key=int)
    return pick, {"routes": len(routes), "gate": len(gate), "pool": len(pool), "drawn": len(pick)}


def draw_kitscenes(paddock: Path, rng: random.Random) -> tuple[list[str], dict]:
    rows = list(
        csv.DictReader((paddock / "src/paddock/adapters/benchmarks/kitscenes/sample_list.csv").open())
    )
    val = [r for r in rows if r["split"] == "val"]
    scenes = sorted({r["scene_id"] for r in val})
    half = set(rng.sample(scenes, len(scenes) // 2))
    pick = sorted(f"{r['scene_id']}/{r['keyframe_index']}" for r in val if r["scene_id"] in half)
    return pick, {
        "val_keyframes": len(val),
        "val_scenes": len(scenes),
        "report_scenes": len(half),
        "report_keyframes": len(pick),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--paddock", "--alpasim", "--navsim-run", "--nuscenes-run", "--b2d-routes"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument(
        "--spent", type=Path, nargs="*", default=[], help="more files naming AlpaSim scenes already driven"
    )
    args = ap.parse_args()
    out = HERE / "report_split"
    out.mkdir(exist_ok=True)
    summary = {"seed": SEED, "date": "2026-12-17"}
    # One generator per benchmark, so adding or fixing one never moves another's draw.
    draws = {
        "alpasim": lambda: draw_alpasim(
            args.alpasim, args.paddock, args.spent, random.Random(f"{SEED}-alpasim")
        ),
        "navsim": lambda: draw_whole_rest(
            args.navsim_run / "samples.jsonl",
            gate_ids(args.paddock, "navsim"),
            lambda s: s["native_id"]["token"],
        ),
        "nuscenes": lambda: draw_whole_rest(
            args.nuscenes_run / "samples.jsonl", gate_ids(args.paddock, "nuscenes"), lambda s: s["sample_id"]
        ),
        "bench2drive": lambda: draw_b2d(args.b2d_routes, args.paddock, random.Random(f"{SEED}-bench2drive")),
        "kitscenes": lambda: draw_kitscenes(args.paddock, random.Random(f"{SEED}-kitscenes")),
    }
    for bench, draw in draws.items():
        ids, info = draw()
        if ids is not None:
            (out / f"{bench}.txt").write_text("".join(i + "\n" for i in ids))
        summary[bench] = info
    summary["neuroncap"] = {"pairs": "all 20 official", "runs": "1-10", "gate_reads": "run 0 of 15 pairs"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
