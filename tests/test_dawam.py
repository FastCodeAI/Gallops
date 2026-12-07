"""H22 (DA-WAM): the next-sample index, and the future predictor's pieces in the dawam overlay.

The overlay's model code needs torch; those tests skip without it (`make check` has no torch)
and run under the Drive-JEPA interpreter. future_predictor.py imports only torch, so it is
loaded from its file, without navsim.
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import pytest

from gallops.drivejepa_wajepa import next_index

FUTURE = (
    Path(__file__).resolve().parents[1]
    / "recipes/drivejepa_wajepa/overlay/dawam/navsim_v2/navsim/agents/drive_jepa_run3a/future_predictor.py"
)


def frames(*times_s: float) -> list[dict]:
    return [{"token": f"t{i}", "timestamp": int(t * 1e6)} for i, t in enumerate(times_s)]


def test_next_index_pairs_only_half_second_steps():
    # t2 -> t3 skips a frame (1.0 s) and is dropped; jitter within the tolerance is kept
    assert next_index.pairs(frames(0.0, 0.5, 1.02, 2.02), 50_000) == {"t0": "t1", "t1": "t2"}


def test_next_index_build_reads_every_log(tmp_path):
    for name, times in (("a", (0.0, 0.5)), ("b", (10.0, 10.5, 11.0))):
        with open(tmp_path / f"{name}.pkl", "wb") as f:
            pickle.dump([{**fr, "token": name + fr["token"]} for fr in frames(*times)], f)
    index, n = next_index.build(tmp_path)
    assert n == 5
    assert index == {"at0": "at1", "bt0": "bt1", "bt1": "bt2"}


def test_next_index_refuses_existing_out(tmp_path):
    out = tmp_path / "idx.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="refusing"):
        next_index.main(["--logs", str(tmp_path), "--out", str(out)])


@pytest.fixture(scope="module")
def fp():
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("dawam_future_predictor", FUTURE)
    mod = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ inside the overlay
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = keep
    torch.manual_seed(0)
    return mod


def test_pool_tokens_averages_each_cell(fp):
    import torch

    x = torch.arange(4 * 512, dtype=torch.float32).reshape(1, 4, 512, 1).expand(1, 4, 512, 3)
    y = fp.pool_tokens(x)
    assert y.shape == (1, 128, 3)
    grid = x[0, 0, :, 0].reshape(16, 32)
    assert torch.isclose(y[0, 0, 0], grid[:4, :4].mean())
    assert torch.isclose(y[0, 9, 0], grid[4:8, 4:8].mean())  # second row of cells, second column


def inputs(torch, b=2, p=5, t=8, c=32):
    return (torch.randn(b, 128, c), torch.randn(b, p, t, c), torch.randn(b, p, t, 3), torch.randn(b, c))


def test_per_path_futures_differ_by_path(fp):
    import torch

    m = fp.FuturePredictor(32, 8, "per_path", queries=8, layers=2).eval()
    out = m(*inputs(torch))
    assert out.shape == (2, 5, 8, 32)
    assert not torch.allclose(out[:, 0], out[:, 1])


def test_shared_future_is_one_per_scene(fp):
    import torch

    m = fp.FuturePredictor(32, 8, "shared").eval()
    scene, tokens, props, ego = inputs(torch)
    out = m(scene, tokens, props, ego)
    assert out.shape == (2, 5, 8, 32)
    assert torch.equal(out[:, 0], out[:, 4])
    # it reads neither the paths nor their tokens
    assert torch.equal(out, m(scene, torch.randn_like(tokens), torch.randn_like(props), ego))


def test_expert_index_is_min_ade(fp):
    import torch

    props = torch.zeros(1, 3, 8, 3)
    props[0, 0, :, 0] = 10.0
    props[0, 1, :, 0] = 1.0
    props[0, 2, :, 1] = -5.0
    expert = torch.zeros(1, 8, 3)
    expert[0, :, 0] = 1.2
    assert fp.expert_index(props, expert).tolist() == [1]


def test_future_loss_drops_invalid_and_trains_through_decoder(fp):
    import torch

    dec = fp.FutureDecoder(32)
    m = fp.FuturePredictor(32, 8, "per_path")
    fut = m(*inputs(torch))[:, 0]
    target = torch.randn(2, 128, 1024)
    pred = dec(fut)
    assert pred.shape == (2, 128, 1024)
    only_first = fp.future_loss(pred, target, torch.tensor([1.0, 0.0]))
    first_alone = fp.future_loss(pred[:1], target[:1], torch.tensor([1.0]))
    assert torch.isclose(only_first, first_alone)
    only_first.backward()
    assert m.queries.grad is not None and m.queries.grad.abs().sum() > 0
    none = fp.future_loss(pred.detach().requires_grad_(), target, torch.zeros(2))
    assert none.item() == 0.0 and none.requires_grad
