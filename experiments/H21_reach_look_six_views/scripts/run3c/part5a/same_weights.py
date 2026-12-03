"""exit 0 if two weights_step#####.pt files hold the same tensors (names, dtypes, shapes, values bit for bit) and cfg; prints why
not otherwise. (The files' bytes also hold args, e.g. the run name and --micro, so sha256 differs even when the weights match.)"""
import sys

import torch

a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])
wa, wb = a["weights"], b["weights"]
bad = sorted(set(wa) ^ set(wb))
bad += [k for k in wa if k in wb and (wa[k].dtype != wb[k].dtype or wa[k].shape != wb[k].shape or not torch.equal(wa[k], wb[k]))]
diff_args = {k: (a["args"].get(k), b["args"].get(k)) for k in set(a["args"]) | set(b["args"]) if a["args"].get(k) != b["args"].get(k)}
print(f"tensors {len(wa)} / {len(wb)}, differing {len(bad)} {bad[:5]}; cfg same {a['cfg'] == b['cfg']}; updates {a['updates']} / {b['updates']}; "
      f"args differing {diff_args}")
sys.exit(0 if not bad and a["cfg"] == b["cfg"] and a["updates"] == b["updates"] else 1)
