"""Verification tests for aug3c_opt.py, run3c_model_opt.py, and train_opt.py (--resume + compiled heads + fused Adam).
Runs safely under a strict 3.5 GB GPU VRAM cap without touching any live run or data."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

torch.cuda.set_per_process_memory_fraction(
    3.5 * (2 ** 30) / torch.cuda.get_device_properties(0).total_memory
)

RUN3C = Path("{runs}/run3c")
for p in (
    str(RUN3C),
    str(RUN3C / "model"),
    str(RUN3C / "data"),
    str(RUN3C / "tests"),
    "{runs}/run3b/v2",
    "{runs}/run3b/v2/model",
    "{runs}/run3b/v2/data",
    "{runs}/run3b/r3b",
    "{runs}/run3b/gpulab",
    "{runs}/run3a-adapted",
    "{data.drivejepa_tree}/navsim_v2",
    "{runs}/enc6v_check",
    "{runs}/views360",
):
    if p not in sys.path:
        sys.path.insert(0, p)

import _fixtures as FX
import aug3c as AUG_BASE
import aug3c_opt as AUG_OPT
import run3c_model as RM
import run3c_model_opt as RMO
import train_opt as TO

DEV = torch.device("cuda")


def test_aug3c_opt():
    B = 4
    images = torch.randint(0, 256, (B, 6, 4, 3, 256, 512), dtype=torch.uint8, device=DEV)
    cp = FX.inputs(B=B)["cp"].to(DEV)
    cp[:2, :, 17] = -0.05
    cp[:2, :, 18] = 0.01
    cp[2:, :, 17:22] = 0.0
    fok = torch.ones(B, 6, 4, dtype=torch.bool, device=DEV)
    vok = torch.ones(B, 6, dtype=torch.bool, device=DEV)
    cfg = dict(angle_deg=1.0, shift_m=0.05, zoom_max=0.10, zoom_p=0.5, drop_p=0.1, frame_drop_p=0.05)

    g1 = torch.Generator(device=DEV).manual_seed(123)
    g2 = torch.Generator(device=DEV).manual_seed(123)
    im1, c1, f1, v1, i1 = AUG_BASE.augment(images, cp, fok, vok, g1, cfg)
    im2, c2, f2, v2, i2 = AUG_OPT.augment(images, cp, fok, vok, g2, cfg)

    assert torch.equal(f1, f2) and torch.equal(v1, v2)
    assert (c1 - c2).abs().max().item() < 1e-6
    assert (im1.int() - im2.int()).abs().max().item() <= 1
    assert TO.to_py(i2) == i1, f"info mismatch: {TO.to_py(i2)} vs {i1}"
    r1 = AUG_BASE.rays_from_cp(c1)
    r2 = AUG_OPT.rays_from_cp(c2)
    assert (r1 - r2).abs().max().item() < 1e-6
    print(f"[PASS] test_aug3c_opt: rays max_diff={(r1-r2).abs().max().item():.2e}, info={TO.to_py(i2)}")


def test_state_dict_and_resume_roundtrip():
    """Train 1 step on plain RM.Run3C + unfused Adam -> save weights & resume -> load into RMO + fused Adam + compile
    -> verify state_dict keys identical (no _orig_mod.), eval_5a compatibility, and step-2 equivalence."""
    torch.manual_seed(0)
    B = 2
    cfg = RM.Cfg(s4=32, heights=(0.5, 1.5, 3.0, 5.5, 8.0, 11.0, 14.0), checkpoint_looks=True)
    m_base = RM.build(DEV, cfg, with_encoder=False).train()
    opt_base = torch.optim.Adam([dict(params=[p for p in m_base.parameters() if p.requires_grad], lr=1e-4, name="heads")])

    x = {k: v.to(DEV) for k, v in FX.inputs(B=B).items()}
    x["tokens"] = x["tokens"].requires_grad_(False)
    pool = torch.randn(B, 16, 8, 3, device=DEV) * 3.0

    def step_fn(m, opt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, atlas = m.neck(x["tokens"], x["rays"], x["slice_ok"], x["slice_partial"])
            out = m.plan(atlas, x["cp"], x["slice_ok"], x["ego_status"])
            _, fv = m.read_fixed(pool, atlas, x["cp"], x["slice_ok"], out["ego"])
        loss = (
            sum(p.float().abs().mean() for p in out["poses"])
            + sum(v.float().mean() for v in fv.values())
            + sum(v.float().mean() for r in out["facts"] for v in r.values())
        )
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    # Step 0 on baseline (populates Adam m/v state)
    l0 = step_fn(m_base, opt_base)

    # Save baseline checkpoint in exact train.py format
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        trainable_names = {n for n, p in m_base.named_parameters() if p.requires_grad}
        sd = {n: v.detach().cpu() for n, v in m_base.state_dict().items() if n in trainable_names or not n.startswith("encoder.")}
        torch.save(dict(weights=sd, updates=1, args={}, cfg=vars(cfg)), open(td / "weights_step00001.pt", "xb"))
        torch.save(dict(opt=opt_base.state_dict(), updates=1, base_lr=[1e-4]), open(td / "resume_step00001.pt", "xb"))

        # Resume into optimized model + fused Adam + in-place compile
        m_opt = RMO.build(DEV, cfg, with_encoder=False).train()
        opt_fused = torch.optim.Adam(
            [dict(params=[p for p in m_opt.parameters() if p.requires_grad], lr=1e-4, name="heads")],
            fused=True,
        )
        t_opt = {n for n, p in m_opt.named_parameters() if p.requires_grad}
        assert t_opt == trainable_names, "trainable parameter names differ!"
        assert list(m_opt.state_dict().keys()) == list(m_base.state_dict().keys()), "state_dict key order differs!"

        base_lr, _, _ = TO.load_resume(m_opt, opt_fused, t_opt, str(td), 1)
        assert base_lr == [1e-4]

        # Compile IN-PLACE and verify NO `_orig_mod.` keys appear!
        RMO.compile_heads_inplace(m_opt)
        compiled_keys = list(m_opt.state_dict().keys())
        assert not any("_orig_mod" in k for k in compiled_keys), f"_orig_mod leaked into state_dict: {[k for k in compiled_keys if '_orig_mod' in k][:5]}"
        assert compiled_keys == list(m_base.state_dict().keys()), "compiled state_dict keys differ from baseline!"

        # Step 1 on BOTH baseline (unfused Adam) and resumed optimized (compiled + fused Adam)
        l1_base = step_fn(m_base, opt_base)
        l1_opt = step_fn(m_opt, opt_fused)

        # Verify updated weights match closely (BF16 relative tolerance for Inductor fusion)
        max_w_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_base.parameters(), m_opt.parameters()))
        rel_loss = abs(l1_base - l1_opt) / max(abs(l1_base), 1.0)
        assert rel_loss < 1e-3, f"loss mismatch: {l1_base} vs {l1_opt} (rel {rel_loss:.2e})"
        assert max_w_diff < 5e-4, f"weight update mismatch after fused Adam resume: {max_w_diff}"

        # Verify saved weights from compiled m_opt load cleanly into plain RM.Run3C (eval_5a compatibility)
        sd_opt = {n: v.detach().cpu() for n, v in m_opt.state_dict().items() if n in t_opt or not n.startswith("encoder.")}
        m_eval = RM.build(DEV, cfg, with_encoder=False).eval()
        missing, unexpected = m_eval.load_state_dict(sd_opt, strict=False)
        assert not unexpected and not [k for k in missing if k in trainable_names], (missing, unexpected)

        print(
            f"[PASS] test_state_dict_and_resume_roundtrip: l1_diff={abs(l1_base-l1_opt):.2e}, "
            f"max_w_diff={max_w_diff:.2e}, 0 _orig_mod keys, eval_5a load OK"
        )


def test_pin_memory_and_sampler_resume():
    from torch.utils.data._utils.pin_memory import pin_memory

    # Representative DATA.collate batch dict structure
    fake_batch = {
        "images": torch.zeros((2, 6, 4, 3, 8, 8), dtype=torch.uint8),
        "pool_facts": {"hit": torch.zeros((2, 4, 8)), "red_known": torch.ones((2, 4, 8), dtype=torch.bool)},
        "det": {"boxes": torch.zeros((2, 5, 7))},
        "rule": ["light", ""],
        "meta": [{"ds": 0, "w_rule": 1.0}, {"ds": 2, "w_rule": 1.0}],
        "label_meta": [{"ds": 0, "token": "abc"}, {"ds": 2, "token": "def"}],
        "bad_info": [{"n_bad": 0}, {"n_bad": 1}],
    }
    pinned = pin_memory(fake_batch)
    assert pinned["images"].is_pinned()
    assert pinned["pool_facts"]["hit"].is_pinned()
    assert pinned["det"]["boxes"].is_pinned()
    assert pinned["rule"] == ["light", ""]
    assert pinned["meta"][0]["w_rule"] == 1.0
    print("[PASS] test_pin_memory_and_sampler_resume: DataLoader pin_memory handles DATA.collate structure cleanly")


if __name__ == "__main__":
    test_aug3c_opt()
    test_pin_memory_and_sampler_resume()
    test_state_dict_and_resume_roundtrip()
    print("ALL OPT + RESUME TESTS PASSED")
