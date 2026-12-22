"""Check 1: is ActWorld-JEPA's frozen base bit-identical to paddock's released Drive-JEPA?

Compares every tensor of the ActWorld NAVSIM v2 checkpoint that lies outside
``_actworld_planner`` with the released Drive-JEPA checkpoint paddock loads
(DRIVEJEPA_CHECKPOINT): names, shapes, dtypes and the largest absolute
difference. Also hashes the released file against ``F2_BASELINE_SHA256``, the
digest ActWorld's agent requires of the base it was built on
(navsim_v2/navsim/agents/actworld_jepa/actworld_agent.py:47).

CPU only, and the checkpoints are memory-mapped: nothing is moved to a GPU.
Run in Drive-JEPA's environment (torch). As run on the training site:

    python check1_base_identity.py \
        --actworld {weights}/actworld/actworld_navsim_v2.ckpt \
        --released {data.navsim.exp}/Drive-JEPA-cache/drive_jepa_perception_based_agent_vitl_v2.ckpt \
        --out {runs}/h21/check1_base_identity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

F2_BASELINE_SHA256 = "740335c800e248598949c2f3c70700da79fe52f5fdc282b887d08fe112d30d05"
PLANNER_PREFIX = "_actworld_planner"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict(path: Path) -> dict[str, torch.Tensor]:
    # weights_only: the ActWorld file comes from a public Hugging Face repo, so it
    # is read without running arbitrary pickled code. Both are Lightning files.
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = payload.get("state_dict", payload)
    return {k: v for k, v in state.items() if torch.is_tensor(v)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--actworld", type=Path, required=True)
    parser.add_argument("--released", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    released_sha = sha256(args.released)
    actworld = state_dict(args.actworld)
    released = state_dict(args.released)

    # Names in both files carry the agent's '_pad_model.' prefix; the planner sits
    # under '_pad_model._actworld_planner.'.
    planner = sorted(k for k in actworld if PLANNER_PREFIX in k)
    base = {k: v for k, v in actworld.items() if PLANNER_PREFIX not in k}

    only_actworld = sorted(set(base) - set(released))
    only_released = sorted(set(released) - set(base))
    shape_mismatch, dtype_mismatch, differ = [], [], []
    max_abs = 0.0
    identical = 0
    for name in sorted(set(base) & set(released)):
        a, r = base[name], released[name]
        if a.shape != r.shape:
            shape_mismatch.append([name, list(a.shape), list(r.shape)])
            continue
        if a.dtype != r.dtype:
            dtype_mismatch.append([name, str(a.dtype), str(r.dtype)])
        if torch.equal(a, r):
            identical += 1
            continue
        diff = (a.double() - r.double()).abs().max().item() if a.numel() else 0.0
        differ.append([name, diff])
        max_abs = max(max_abs, diff)

    bit_identical = not (only_actworld or only_released or shape_mismatch or dtype_mismatch or differ)
    report = {
        "actworld_file": args.actworld.name,
        "actworld_sha256": sha256(args.actworld),
        "released_file": args.released.name,
        "released_sha256": released_sha,
        "released_matches_F2_BASELINE_SHA256": released_sha == F2_BASELINE_SHA256,
        "actworld_tensors": len(actworld),
        "actworld_planner_tensors": len(planner),
        "actworld_planner_params": int(sum(actworld[k].numel() for k in planner)),
        "actworld_base_tensors": len(base),
        "released_tensors": len(released),
        "compared": len(set(base) & set(released)),
        "bit_identical_tensors": identical,
        "only_in_actworld_base": only_actworld,
        "only_in_released": only_released,
        "shape_mismatch": shape_mismatch,
        "dtype_mismatch": dtype_mismatch,
        "values_differ": differ,
        "max_abs_diff": max_abs,
        "base_bit_identical": bit_identical,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: v for k, v in report.items() if not isinstance(v, list)}
    summary.update({k: len(v) for k, v in report.items() if isinstance(v, list)})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
