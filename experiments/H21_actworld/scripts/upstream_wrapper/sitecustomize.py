"""In-memory wrapper for ActWorld's own navsim_v2/run_navtest.sh (H21.r1).

Python imports `sitecustomize` at start-up from the first directory on
PYTHONPATH that holds one, in every process -- the scorer and each of its pool
workers. This one does nothing unless H21_ACTWORLD_WRAP=1, and then two things:

1. **The checkpoint fields.** The published actworld_navsim_v2.ckpt holds only
   its state dict, so under run_navtest.sh's own overrides (critic variant
   f2_base_residual, stage actor) upstream's restore reads it as "legacy" and
   refuses it. (For r2, H21_ACTWORLD_VARIANT=legacy: the supplied variant is legacy.) Upstream's reader, `ActWorldJEPAAgent._checkpoint_payload`, is
   wrapped so that the file named by H21_ACTWORLD_CHECKPOINT gets the two
   fields it lacks, with run_navtest.sh's own values, after it is read and
   before the check. Fields already present are kept; no tensor is touched; the
   file on disk keeps its sha256. Each supply is logged to stderr.

2. **The plans.** `navsim.evaluate.pdm_score.pdm_score` is wrapped, before
   run_pdm_score.py imports it by name, to append each scenario's plan to
   H21_PLAN_DUMP as paddock's proxy dumps it (`token`, `navsim_poses`), so
   paddock's scorer can score the same plans (paddock_replay). Scores are
   upstream's own; the wrapper only reads the trajectory it is handed.

As run on the training site: PYTHONPATH=<this folder> bash run_navtest.sh ...
(see run_upstream_navtest.sh beside it).
"""

import os
import sys

if os.environ.get("H21_ACTWORLD_WRAP") == "1":
    import json
    from pathlib import Path

    # H21_ACTWORLD_VARIANT: the critic variant the run is configured with (r1: the
    # release's f2_base_residual, the default; r2: legacy, passed to run_navtest.sh
    # as a later agent.config.actworld_critic_variant override). The supplied
    # field follows it, so upstream's check judges the configured variant.
    _FIELDS = {
        "actworld_critic_variant": os.environ.get("H21_ACTWORLD_VARIANT", "f2_base_residual"),
        "actworld_training_stage": "actor",
    }
    _CHECKPOINT = os.environ["H21_ACTWORLD_CHECKPOINT"]
    _DUMP = os.environ["H21_PLAN_DUMP"]

    from navsim.agents.actworld_jepa import actworld_agent as _agent_module

    _cls = _agent_module.ActWorldJEPAAgent
    _original = _cls.__dict__["_checkpoint_payload"].__func__

    def _checkpoint_payload(cls, path, *, f2_baseline=False):
        checkpoint = _original(cls, path, f2_baseline=f2_baseline)
        if not f2_baseline and os.path.realpath(str(path)) == os.path.realpath(_CHECKPOINT):
            supplied = sorted(k for k in _FIELDS if k not in checkpoint)
            for key in supplied:
                checkpoint[key] = _FIELDS[key]
            print(f"h21 wrapper: supplied {supplied} to {path} (pid {os.getpid()})", file=sys.stderr, flush=True)
        return checkpoint

    _cls._checkpoint_payload = classmethod(_checkpoint_payload)

    from navsim.evaluate import pdm_score as _score_module

    _score = _score_module.pdm_score

    def pdm_score(metric_cache, model_trajectory, *args, **kwargs):
        try:
            line = {
                "token": Path(metric_cache.file_path).parent.name,
                "log_name": metric_cache.log_name,
                "navsim_poses": [[round(float(v), 6) for v in pose] for pose in model_trajectory.poses],
            }
            with open(_DUMP, "a") as handle:
                handle.write(json.dumps(line) + "\n")
        except Exception as exc:  # a diagnostic must not change the run
            print(f"h21 wrapper: plan not dumped: {exc!r}", file=sys.stderr, flush=True)
        return _score(metric_cache, model_trajectory, *args, **kwargs)

    _score_module.pdm_score = pdm_score
    print(f"h21 wrapper: active in pid {os.getpid()}", file=sys.stderr, flush=True)
