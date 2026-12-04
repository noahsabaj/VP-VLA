"""mimic-P v2 LoRA checkpoint fusion and closed-loop 4-task smoke gate.

Fixes the catastrophic BC forgetting observed in mimic-P v1 (full-parameter 470M DiT
fine-tuning at lr=1e-4, bsz=8, wd=0.1, no EMA, replaced normalization statistics):
  1. Fuses PEFT LoRA checkpoints (lora_A / lora_B / base_layer) back into base
     World2ActionDIT weight keys using the exact trained lora_alpha, verifying 100%
     key/shape parity against the released pretrained Bridge action decoder.
  2. Runs a fast closed-loop 16-episode 4-task unseen-layout (e11) smoke gate
     comparing mimic-0 against every saved mimic-P v2 checkpoint (disabling CUDA
     graphs during hot-swapping and caching exact T5 task embeddings) before
     committing GPU hours to full 400-episode paper evaluations.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

BRIDGE_TASKS: tuple[str, ...] = (
    "PutSpoonOnTableClothInScene-v0",
    "PutCarrotOnPlateInScene-v0",
    "PutEggplantInBasketScene-v0",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
)

DEFAULT_EXP_RAW = (
    "w2a_bridge_planner_v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused_lr1.000e-04_layer20_bsz8"
)


def fuse_lora_state_dict(
    state_dict: dict[str, Any],
    *,
    lora_alpha: float,
    prefix: str = "net.",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fuse PEFT LoRA adapter weights into base linear layers in float32.

    Args:
        state_dict: Raw checkpoint dictionary saved by `World2ActionModel.state_dict()`.
        lora_alpha: Exact `lora_alpha` hyperparameter used during training.
        prefix: Key prefix to select (`"net."` or `"net_ema."`). Output keys always use `"net."`.

    Returns:
        `(fused_state_dict, summary)` where every fused key is normalized under `"net."`
        with no remaining `lora_A`, `lora_B`, or `.base_layer` keys.
    """
    import torch

    if lora_alpha <= 0:
        raise ValueError(f"lora_alpha must be positive, got {lora_alpha}")

    selected = {k: v for k, v in state_dict.items() if k.startswith(prefix)}
    if not selected:
        # Support checkpoints saved without a prefix
        selected = {f"{prefix}{k}": v for k, v in state_dict.items() if not k.startswith("net_ema.")}

    fused: dict[str, Any] = {}
    lora_rank: int | None = None
    n_fused = 0
    consumed: set[str] = set()

    for key in sorted(selected.keys()):
        if "lora_A" not in key:
            continue
        b_key = key.replace("lora_A", "lora_B")
        base_key = key.replace("lora_A.default", "base_layer")
        if b_key not in selected:
            raise KeyError(f"Missing paired lora_B tensor for {key!r} (expected {b_key!r})")
        if base_key not in selected:
            raise KeyError(f"Missing base_layer tensor for {key!r} (expected {base_key!r})")

        a_w = selected[key]
        b_w = selected[b_key]
        base_w = selected[base_key]

        this_rank = int(a_w.shape[0])
        if lora_rank is None:
            lora_rank = this_rank
        elif lora_rank != this_rank:
            raise ValueError(f"Inconsistent LoRA rank: expected {lora_rank}, got {this_rank} at {key}")

        scale = float(lora_alpha) / float(this_rank)
        delta = (b_w.to(torch.float32) @ a_w.to(torch.float32)) * scale
        if delta.shape != base_w.shape:
            raise ValueError(f"Shape mismatch fusing {key}: delta {tuple(delta.shape)} vs base {tuple(base_w.shape)}")

        merged = (base_w.to(torch.float32) + delta).to(dtype=base_w.dtype)
        out_key = "net." + base_key[len(prefix) :].replace(".base_layer", "")
        fused[out_key] = merged
        consumed.update((key, b_key, base_key))
        n_fused += 1

    for key, val in selected.items():
        if key in consumed:
            continue
        if "lora_" in key or ".base_layer." in key:
            raise ValueError(f"Unfused LoRA artifact key left behind: {key!r}")
        out_key = "net." + key[len(prefix) :]
        fused[out_key] = val

    if n_fused == 0:
        raise ValueError(f"No LoRA adapter tensors (lora_A) found under prefix {prefix!r}")

    summary = {
        "n_fused_layers": n_fused,
        "lora_rank": lora_rank,
        "lora_alpha": float(lora_alpha),
        "total_keys": len(fused),
        "source_prefix": prefix,
    }
    return fused, summary


def fuse_lora_checkpoint(
    ckpt_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    lora_alpha: float,
    prefix: str = "net.",
    ref_ckpt: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load a LoRA checkpoint from disk, fuse adapters, optionally validate against a reference, and save."""
    import torch

    ckpt_p = pathlib.Path(ckpt_path)
    out_p = pathlib.Path(out_path)
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    fused, summary = fuse_lora_state_dict(raw, lora_alpha=lora_alpha, prefix=prefix)

    if ref_ckpt is not None:
        ref = torch.load(pathlib.Path(ref_ckpt), map_location="cpu", weights_only=False)
        ref_norm = {(k if k.startswith("net.") else f"net.{k}"): v for k, v in ref.items()}
        only_ref = sorted(set(ref_norm.keys()) - set(fused.keys()))
        only_fused = sorted(set(fused.keys()) - set(ref_norm.keys()))
        if only_ref or only_fused:
            raise ValueError(f"Key mismatch vs ref_ckpt: only_ref={only_ref[:5]}, only_fused={only_fused[:5]}")

        changed = 0
        sq_diff = 0.0
        sq_ref = 0.0
        max_abs = 0.0
        for k, rv in ref_norm.items():
            fv = fused[k]
            if not isinstance(rv, torch.Tensor) or not isinstance(fv, torch.Tensor):
                continue
            if fv.shape != rv.shape:
                raise ValueError(f"Shape mismatch at {k}: fused={tuple(fv.shape)} vs ref={tuple(rv.shape)}")
            if rv.numel() == 0:
                continue
            diff = (fv.to(torch.float32) - rv.to(torch.float32)).abs()
            dmax = float(diff.max().item())
            if dmax > 0.0:
                changed += 1
            if dmax > max_abs:
                max_abs = dmax
            sq_diff += float((diff * diff).sum().item())
            sq_ref += float((rv.to(torch.float32) ** 2).sum().item())

        summary["ref_keys_exact_match"] = True
        summary["tensors_changed_vs_ref"] = changed
        summary["rel_l2_diff_vs_ref"] = float((sq_diff**0.5) / (sq_ref**0.5 + 1e-12))
        summary["max_abs_diff_vs_ref"] = max_abs

    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fused, out_p)
    summary["input"] = str(ckpt_p)
    summary["output"] = str(out_p)
    return summary


def select_best_checkpoint(
    mimic0_result: dict[str, Any],
    candidate_results: list[dict[str, Any]],
    *,
    min_abs_sr: float = 0.4375,
    max_drop_below_mimic0: float = 0.0625,
) -> dict[str, Any]:
    """Choose the best fused checkpoint and decide whether it passes the closed-loop smoke gate.

    Tie-breaking order: highest overall SR -> highest StackCube SR -> highest grasp rate -> latest iteration.
    """
    if not candidate_results:
        return {
            "passed": False,
            "reason": "no candidate checkpoints evaluated",
            "mimic0_sr": float(mimic0_result.get("overall_sr", 0.0)),
            "threshold_sr": float(min_abs_sr),
            "best": None,
        }

    mimic0_sr = float(mimic0_result["overall_sr"])
    threshold = max(float(min_abs_sr), mimic0_sr - float(max_drop_below_mimic0))

    def _rank_key(item: dict[str, Any]) -> tuple[float, float, float, int]:
        tasks = item.get("tasks", {})
        stack_sr = float(tasks.get("StackGreenCubeOnYellowCubeBakedTexInScene-v0", {}).get("sr", 0.0))
        return (
            float(item["overall_sr"]),
            stack_sr,
            float(item.get("grasp_rate", 0.0)),
            int(item.get("iteration", 0)),
        )

    best = max(candidate_results, key=_rank_key)
    best_sr = float(best["overall_sr"])
    passed = best_sr >= threshold - 1e-9
    reason = (
        f"PASSED: {best['name']} SR={best_sr:.3f} >= threshold={threshold:.3f} (mimic0={mimic0_sr:.3f})"
        if passed
        else f"FAILED: best {best['name']} SR={best_sr:.3f} < threshold={threshold:.3f} (mimic0={mimic0_sr:.3f})"
    )
    return {
        "passed": passed,
        "reason": reason,
        "mimic0_sr": mimic0_sr,
        "threshold_sr": threshold,
        "best": best,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_smoke_server(args: argparse.Namespace) -> None:
    """Fast no-CUDA-graph RPC inference server for multi-checkpoint closed-loop smoke gating."""
    ckpt_root = pathlib.Path(args.checkpoints)
    os.environ["COSMOS_PREDICT2_ARGS"] = f"--checkpoints {ckpt_root}"

    for p in (args.repo_dir, f"{args.mimic_root}/model", f"{args.mimic_root}/eval/bridge/SimplerEnv"):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    import safetensors.numpy as stn
    import torch
    from cosmos_predict2.configs.config import make_config
    from cosmos_predict2.data.action.utils import extract_normalization_types
    from cosmos_predict2.pipelines.video2world import Video2WorldPipeline
    from cosmos_predict2.pipelines.video2world2action import Video2World2ActionPipeline
    from cosmos_predict2.pipelines.world2action import World2ActionPipeline
    from imaginaire.lazy_config import instantiate
    from imaginaire.utils.config_helper import override
    from simpler_env.policies.vam.video_action_model import VAMInference

    from vpvla.services.rpc import RpcServer

    # Load exact T5 embeddings for all 4 Bridge tasks from converted planner episodes (instant startup!)
    lang_map: dict[str, torch.Tensor] = {}
    ep_dir = pathlib.Path(args.episodes_dir)
    for prefix in ("PutSpoon", "PutCarrot", "StackGreen", "PutEggplant"):
        matches = sorted(ep_dir.glob(f"{prefix}*.safetensors"))
        if not matches:
            raise FileNotFoundError(f"No episode matching {prefix}*.safetensors in {ep_dir}")
        d = stn.load_file(matches[0])
        instr = bytes(d["language_instruction"].reshape(-1).tolist()).decode("utf-8").strip("\x00")
        t = torch.from_numpy(d["language_embedding"]).cuda().to(torch.bfloat16)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        lang_map[instr] = t

    def encode_prompt_fast(prompt: Any, **kw: Any) -> torch.Tensor:
        p = prompt[0] if isinstance(prompt, list) else prompt
        if p in lang_map:
            return lang_map[p]
        for k, v in lang_map.items():
            if k.strip().lower() == str(p).strip().lower():
                return v
        raise KeyError(f"Unmatched prompt {p!r}; available={list(lang_map.keys())}")

    cfg = override(make_config(), ["--", f"experiment={args.experiment}"])
    cfg.model.config.video_pipe_config.guardrail_config.enabled = False
    v2w = Video2WorldPipeline.from_config(
        config=cfg.model.config.video_pipe_config,
        dit_path=args.video_model,
        device="cuda",
        torch_dtype=torch.bfloat16,
        load_ema_to_reg=False,
        use_text_encoder=False,
    )
    v2w.encode_prompt = encode_prompt_fast
    w2a = World2ActionPipeline.from_config(
        config=cfg.model.config.pipe_config,
        dit_path=args.init_action_model,
        device="cuda",
        dtype=torch.bfloat16,
    )
    data_cfg = instantiate(cfg.data_config)
    norm_types = extract_normalization_types(data_cfg.policy_io.policy_io)
    concat_groups = data_cfg.policy_io.concat_groups

    pipe = Video2World2ActionPipeline(v2w, w2a).cuda()

    class NoGraphWrapper:
        """Guarantees swapped w2a.dit weights never replay a stale captured CUDA graph."""

        def __call__(self, *a: Any, **kw: Any) -> Any:
            kw["use_cuda_graphs"] = False
            return pipe(*a, **kw)

    vam = object.__new__(VAMInference)
    vam.model = NoGraphWrapper()
    vam._image_horizon = 5
    vam._lowdim_horizon = 1
    vam.stop_video_denoising_step = 0
    vam.num_execute_actions = 5
    vam.is_hil = False
    vam.reset("")

    def load_ckpt(ckpt: str, stats_path: str) -> None:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        compat = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
        w2a.dit.load_state_dict(compat, strict=True, assign=True)
        w2a.dit = w2a.dit.to(device="cuda", dtype=torch.bfloat16).eval()
        stats = json.loads(pathlib.Path(stats_path).read_text())
        w2a.normalizer.build_from_stats(
            stats,
            normalization_types=norm_types,
            concat_groups=concat_groups,
            device="cuda",
            dtype=torch.bfloat16,
        )
        torch.cuda.empty_cache()

    def handle(req: dict[str, Any]) -> dict[str, Any]:
        op = req["op"]
        if op == "load":
            load_ckpt(req["ckpt"], req["stats"])
            return {"ok": True}
        if op == "reset":
            vam.reset(req["task"])
            return {"ok": True}
        if op == "step":
            pose = SimpleNamespace(p=np.asarray(req["ee_p"]), q=np.asarray(req["ee_q"]))
            act = vam.step(req["image"], req["task"], pose, float(req["gripper"]))
            return {
                "world_vector": np.asarray(act["world_vector"]),
                "rot_axangle": np.asarray(act["rot_axangle"]),
                "gripper": np.asarray(act["gripper"]),
            }
        raise ValueError(f"Unknown op: {op!r}")

    RpcServer(handler=handle, host="127.0.0.1", port=args.port, idle_timeout=1800).serve_forever()


def _parse_iteration(path: pathlib.Path) -> int:
    stem = path.stem
    for part in stem.split("_"):
        if part.isdigit():
            return int(part)
    return 0


def _run_smoke_gate(args: argparse.Namespace) -> None:
    """Evaluate mimic-0 + fused candidate checkpoints on unseen e11 episodes across all 4 Bridge tasks."""
    if args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)

    from vpvla.controllers.base import StepAction
    from vpvla.services.mimic_video import scale_gripper_opening
    from vpvla.services.rpc import RpcClient
    from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env

    ensure_headless_env()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    port = _find_free_port()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["COSMOS_PREDICT2_ARGS"] = f"--checkpoints {args.checkpoints}"

    srv_log_path = out_dir / "smoke_server.log"
    srv_log = srv_log_path.open("w")
    cmd = [
        args.mimic_python,
        str(pathlib.Path(__file__).resolve()),
        "smoke-server",
        "--port",
        str(port),
        "--repo-dir",
        args.repo_dir,
        "--mimic-root",
        args.mimic_root,
        "--checkpoints",
        args.checkpoints,
        "--episodes-dir",
        args.episodes_dir,
        "--experiment",
        args.experiment,
        "--video-model",
        args.video_model,
        "--init-action-model",
        args.mimic0_ckpt,
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=srv_log, stderr=subprocess.STDOUT)

    rpc: RpcClient | None = None
    try:
        for _ in range(180):
            if proc.poll() is not None:
                tail = srv_log_path.read_text()[-2500:]
                raise RuntimeError(f"smoke-server exited rc={proc.returncode}:\n{tail}")
            try:
                rpc = RpcClient("127.0.0.1", port, connect_timeout=2.0)
                break
            except Exception:
                time.sleep(1.0)
        if rpc is None:
            raise RuntimeError("Timed out waiting for smoke-server")

        def eval_one(name: str, ckpt: str, stats: str, iteration: int) -> dict[str, Any]:
            t0 = time.perf_counter()
            rpc.call({"op": "load", "ckpt": ckpt, "stats": stats})
            per_task: dict[str, Any] = {}
            tot_succ = 0
            tot_grasp = 0
            tot_eps = 0
            for task in BRIDGE_TASKS:
                ad = SimplerAdapter(task, args.simplerenv_path, max_episode_steps=120)
                t_succ = 0
                t_grasp = 0
                min_zs: list[float] = []
                try:
                    for ep in range(args.episodes_per_task):
                        obs = ad.reset(episode_id=ep, layout_seed=args.layout_seed, layout_per_episode=True)
                        rpc.call({"op": "reset", "task": obs.instruction})
                        ep_s = False
                        ep_g = False
                        min_z = 9.0
                        for _ in range(120):
                            g_in = scale_gripper_opening(obs.robot.finger_mean)
                            ans = rpc.call(
                                {
                                    "op": "step",
                                    "image": np.ascontiguousarray(obs.rgb),
                                    "task": obs.instruction,
                                    "ee_p": obs.robot.ee_pose[:3],
                                    "ee_q": obs.robot.ee_pose[3:],
                                    "gripper": g_in,
                                }
                            )
                            obs, done, trunc, info = ad.step(
                                StepAction(
                                    world_vector=np.asarray(ans["world_vector"], dtype=np.float64).reshape(3),
                                    rot_axangle=np.asarray(ans["rot_axangle"], dtype=np.float64).reshape(3),
                                    gripper=float(np.asarray(ans["gripper"]).reshape(-1)[0]),
                                )
                            )
                            min_z = min(min_z, float(obs.robot.ee_pose[2]))
                            if info.get("is_src_obj_grasped"):
                                ep_g = True
                            if info.get("success"):
                                ep_s = True
                                break
                            if done or trunc:
                                break
                        t_succ += int(ep_s)
                        t_grasp += int(ep_g)
                        min_zs.append(min_z)
                finally:
                    ad.close()
                n = args.episodes_per_task
                per_task[task] = {
                    "successes": t_succ,
                    "grasps": t_grasp,
                    "episodes": n,
                    "sr": t_succ / n,
                    "grasp_rate": t_grasp / n,
                    "mean_min_z": float(np.mean(min_zs)),
                }
                tot_succ += t_succ
                tot_grasp += t_grasp
                tot_eps += n

            elapsed = time.perf_counter() - t0
            row = {
                "name": name,
                "ckpt": ckpt,
                "stats": stats,
                "iteration": iteration,
                "successes": tot_succ,
                "grasps": tot_grasp,
                "episodes": tot_eps,
                "overall_sr": tot_succ / tot_eps,
                "grasp_rate": tot_grasp / tot_eps,
                "seconds": round(elapsed, 1),
                "tasks": per_task,
            }
            task_str = " ".join(f"{t[:6]}={per_task[t]['successes']}/{per_task[t]['episodes']}" for t in BRIDGE_TASKS)
            print(
                f"[SMOKE] {name:20s} | total={tot_succ:2d}/{tot_eps} ({100 * row['overall_sr']:5.1f}%) "
                f"grasp={tot_grasp:2d}/{tot_eps} | {task_str} ({elapsed:.0f}s)",
                flush=True,
            )
            return row

        mimic0_res = eval_one("mimic0_ref", args.mimic0_ckpt, args.stats, iteration=0)
        cand_results: list[dict[str, Any]] = []
        for ckpt_str in args.candidates:
            cp = pathlib.Path(ckpt_str)
            cand_results.append(eval_one(cp.stem, str(cp), args.stats, iteration=_parse_iteration(cp)))

        decision = select_best_checkpoint(
            mimic0_res,
            cand_results,
            min_abs_sr=args.min_abs_sr,
            max_drop_below_mimic0=args.max_drop_below_mimic0,
        )
        report = {
            "layout_seed": args.layout_seed,
            "episodes_per_task": args.episodes_per_task,
            "stats": args.stats,
            "mimic0_ref": mimic0_res,
            "candidates": cand_results,
            "decision": decision,
        }
        report_path = out_dir / "smoke_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[SMOKE DECISION] {decision['reason']}", flush=True)
        print(f"[SMOKE REPORT] wrote {report_path}", flush=True)
    finally:
        if rpc is not None:
            rpc.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        srv_log.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="mimic-P v2 LoRA fusion & closed-loop smoke gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fuse = sub.add_parser("fuse", help="Fuse LoRA weights into base World2ActionDIT checkpoint")
    p_fuse.add_argument("--ckpt", required=True)
    p_fuse.add_argument("--out", required=True)
    p_fuse.add_argument("--lora-alpha", type=float, required=True)
    p_fuse.add_argument("--prefix", default="net.")
    p_fuse.add_argument("--ref-ckpt", default=None)

    p_srv = sub.add_parser("smoke-server", help="Internal no-CUDA-graph inference server")
    p_srv.add_argument("--port", type=int, required=True)
    p_srv.add_argument("--repo-dir", required=True)
    p_srv.add_argument("--mimic-root", required=True)
    p_srv.add_argument("--checkpoints", required=True)
    p_srv.add_argument("--episodes-dir", required=True)
    p_srv.add_argument("--experiment", default=DEFAULT_EXP_RAW)
    p_srv.add_argument("--video-model", required=True)
    p_srv.add_argument("--init-action-model", required=True)

    p_gate = sub.add_parser("smoke-gate", help="Run 4-task unseen-layout smoke gate against mimic-0")
    p_gate.add_argument("--repo-dir", required=True)
    p_gate.add_argument("--mimic-root", required=True)
    p_gate.add_argument("--mimic-python", required=True)
    p_gate.add_argument("--simplerenv-path", required=True)
    p_gate.add_argument("--checkpoints", required=True)
    p_gate.add_argument("--episodes-dir", required=True)
    p_gate.add_argument("--experiment", default=DEFAULT_EXP_RAW)
    p_gate.add_argument("--video-model", required=True)
    p_gate.add_argument("--mimic0-ckpt", required=True)
    p_gate.add_argument("--stats", required=True)
    p_gate.add_argument("--candidates", nargs="+", required=True)
    p_gate.add_argument("--out-dir", required=True)
    p_gate.add_argument("--gpu", type=int, default=0)
    p_gate.add_argument("--layout-seed", type=int, default=11)
    p_gate.add_argument("--episodes-per-task", type=int, default=4)
    p_gate.add_argument("--min-abs-sr", type=float, default=0.4375)
    p_gate.add_argument("--max-drop-below-mimic0", type=float, default=0.0625)

    args = parser.parse_args(argv)
    if args.cmd == "fuse":
        summary = fuse_lora_checkpoint(
            args.ckpt,
            args.out,
            lora_alpha=args.lora_alpha,
            prefix=args.prefix,
            ref_ckpt=args.ref_ckpt,
        )
        print(json.dumps(summary, indent=2))
    elif args.cmd == "smoke-server":
        _run_smoke_server(args)
    elif args.cmd == "smoke-gate":
        _run_smoke_gate(args)


if __name__ == "__main__":
    main()
