"""Run 3C on NAVSIM: the run3c adapter with the four cameras the gate's NAVSIM data has (model.yaml sets RUN3C_CAMERAS and
RUN3C_DISTORTION=navsim). See adapters/models/run3c/policy.py."""

from paddock.adapters.models.run3c.policy import Run3CPolicy

POLICY = Run3CPolicy
