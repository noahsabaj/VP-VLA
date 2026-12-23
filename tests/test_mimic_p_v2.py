"""Unit tests for mimic-P v2 LoRA checkpoint fusion and smoke-gate selection logic."""

from __future__ import annotations

import pathlib

import pytest

from experiments.paper import mimic_p_v2
from experiments.paper.mimic_p_v2 import (
    BRIDGE_TASKS,
    fuse_lora_checkpoint,
    fuse_lora_state_dict,
    select_best_checkpoint,
)

torch = pytest.importorskip("torch")


def _make_fake_lora_state_dict(*, rank: int = 16, lora_alpha: float = 16.0, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    base_w = torch.randn(32, 24, generator=gen, dtype=torch.bfloat16)
    a_w = torch.randn(rank, 24, generator=gen, dtype=torch.float32) * 0.05
    b_w = torch.randn(32, rank, generator=gen, dtype=torch.float32) * 0.05
    norm_w = torch.ones(32, dtype=torch.bfloat16)

    raw_lora = {
        "net.blocks.0.mlp.layer1.base_layer.weight": base_w.clone(),
        "net.blocks.0.mlp.layer1.lora_A.default.weight": a_w.clone(),
        "net.blocks.0.mlp.layer1.lora_B.default.weight": b_w.clone(),
        "net.blocks.0.norm.weight": norm_w.clone(),
    }
    ref_base = {
        "net.blocks.0.mlp.layer1.weight": base_w.clone(),
        "net.blocks.0.norm.weight": norm_w.clone(),
    }
    expected_w = (base_w.float() + (lora_alpha / rank) * (b_w @ a_w)).to(torch.bfloat16)
    return raw_lora, ref_base, expected_w


def test_fuse_lora_state_dict_exact_math_and_keys():
    raw_lora, ref_base, expected_w = _make_fake_lora_state_dict(rank=16, lora_alpha=32.0)
    fused, summary = fuse_lora_state_dict(raw_lora, lora_alpha=32.0)

    assert set(fused.keys()) == set(ref_base.keys())
    assert summary["n_fused_layers"] == 1
    assert summary["lora_rank"] == 16
    assert summary["lora_alpha"] == 32.0
    assert fused["net.blocks.0.mlp.layer1.weight"].dtype == torch.bfloat16
    assert torch.equal(fused["net.blocks.0.mlp.layer1.weight"], expected_w)

    # Check exact float32 algebraic equivalence + bfloat16 rounding tolerance
    x = torch.randn(4, 24, dtype=torch.float32, generator=torch.Generator().manual_seed(1))
    a_w = raw_lora["net.blocks.0.mlp.layer1.lora_A.default.weight"]
    b_w = raw_lora["net.blocks.0.mlp.layer1.lora_B.default.weight"]
    base_w = raw_lora["net.blocks.0.mlp.layer1.base_layer.weight"].float()
    y_lora = x @ base_w.T + (32.0 / 16.0) * ((x @ a_w.T) @ b_w.T)
    y_fused_bf16 = x @ fused["net.blocks.0.mlp.layer1.weight"].float().T
    rel_err = (y_lora - y_fused_bf16).norm() / (y_lora.norm() + 1e-12)
    assert rel_err.item() < 5e-3

    raw_f32 = {k: v.float() for k, v in raw_lora.items()}
    fused_f32, _ = fuse_lora_state_dict(raw_f32, lora_alpha=32.0)
    y_fused_f32 = x @ fused_f32["net.blocks.0.mlp.layer1.weight"].T
    assert (y_lora - y_fused_f32).abs().max().item() < 1e-5


def test_fuse_lora_checkpoint_roundtrip_and_ref_validation(tmp_path: pathlib.Path):
    raw_lora, ref_base, _ = _make_fake_lora_state_dict(rank=8, lora_alpha=16.0, seed=7)
    ckpt_p = tmp_path / "iter_000000100.pt"
    ref_p = tmp_path / "ref.pt"
    out_p = tmp_path / "iter_000000100_fused.pt"
    torch.save(raw_lora, ckpt_p)
    torch.save(ref_base, ref_p)

    summary = fuse_lora_checkpoint(ckpt_p, out_p, lora_alpha=16.0, ref_ckpt=ref_p)
    assert out_p.is_file()
    assert summary["ref_keys_exact_match"] is True
    assert summary["tensors_changed_vs_ref"] == 1
    assert summary["rel_l2_diff_vs_ref"] > 0.0

    # Extra key in ref must fail loudly
    bad_ref = tmp_path / "bad_ref.pt"
    ref_base["net.extra.weight"] = torch.zeros(4)
    torch.save(ref_base, bad_ref)
    with pytest.raises(ValueError, match="Key mismatch"):
        fuse_lora_checkpoint(ckpt_p, out_p, lora_alpha=16.0, ref_ckpt=bad_ref)


def test_fuse_lora_state_dict_rejects_broken_inputs():
    raw_lora, _, _ = _make_fake_lora_state_dict()
    del raw_lora["net.blocks.0.mlp.layer1.lora_B.default.weight"]
    with pytest.raises(KeyError, match="Missing paired lora_B"):
        fuse_lora_state_dict(raw_lora, lora_alpha=16.0)

    with pytest.raises(ValueError, match="lora_alpha must be positive"):
        fuse_lora_state_dict(raw_lora, lora_alpha=0.0)

    with pytest.raises(ValueError, match="No LoRA adapter tensors"):
        fuse_lora_state_dict({"net.norm.weight": torch.ones(4)}, lora_alpha=16.0)


def test_select_best_checkpoint_pass_fail_and_tiebreak():
    def _mk(name: str, sr: float, stack_sr: float, grasp: float, it: int):
        tasks = {t: {"sr": sr} for t in BRIDGE_TASKS}
        tasks["StackGreenCubeOnYellowCubeBakedTexInScene-v0"] = {"sr": stack_sr}
        return {
            "name": name,
            "ckpt": f"/tmp/{name}.pt",
            "overall_sr": sr,
            "grasp_rate": grasp,
            "iteration": it,
            "tasks": tasks,
        }

    mimic0 = _mk("mimic0_ref", 0.50, 0.25, 0.75, 0)

    # Collapse fails gate
    d_fail = select_best_checkpoint(mimic0, [_mk("iter_100", 0.125, 0.0, 0.25, 100)])
    assert d_fail["passed"] is False
    assert "FAILED" in d_fail["reason"]

    # Strong candidate passes; StackCube SR breaks overall SR tie
    c1 = _mk("iter_200", 0.5625, 0.25, 0.80, 200)
    c2 = _mk("iter_300", 0.5625, 0.50, 0.75, 300)
    d_pass = select_best_checkpoint(mimic0, [c1, c2])
    assert d_pass["passed"] is True
    assert d_pass["best"]["name"] == "iter_300"


def test_smoke_gate_reports_client_faults_and_the_last_connection_error(tmp_path, monkeypatch):
    class Server:
        returncode = None

        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout):
            return 0

    attempts = []

    def connect_with(error):
        def client(*args, **kwargs):
            attempts.append(1)
            raise error

        attempts.clear()
        monkeypatch.setattr("vpvla.services.rpc.RpcClient", client)
        mimic_p_v2.main(argv)

    argv = ["smoke-gate", "--candidates", "a.pt", "--repo-dir", str(pathlib.Path(__file__).parents[1])]
    for flag in ("mimic-root", "checkpoints", "episodes-dir", "video-model", "mimic-python", "simplerenv-path"):
        argv += [f"--{flag}", "unused"]
    argv += ["--mimic0-ckpt", "unused", "--stats", "unused", "--out-dir", str(tmp_path)]
    monkeypatch.setattr("vpvla.sim.adapter.ensure_headless_env", lambda: None)
    monkeypatch.setattr(mimic_p_v2.subprocess, "Popen", Server)
    monkeypatch.setattr(mimic_p_v2.time, "sleep", lambda seconds: None)

    with pytest.raises(ImportError, match="websockets"):
        connect_with(ImportError("No module named websockets"))
    assert len(attempts) == 1
    refused = TimeoutError("connection refused")
    with pytest.raises(RuntimeError, match="Timed out") as caught:
        connect_with(refused)
    assert caught.value.__cause__ is refused and len(attempts) == 180
