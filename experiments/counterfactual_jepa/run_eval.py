"""Train factual JEPA predictors strictly on unpaired transitions and evaluate arXiv:2611.24778
residual reuse across:
- 3 representations: state_oracle (17-D), frozen dinov2_base, frozen siglip2_base
- 4 horizons: h in {1, 3, 5, 10}
- 4 disturbance regimes: additive_ee_drift, mass_friction, discontinuous_contact, multiplicative_gain
- Paired counterfactual R^2 (latent, physical level, physical delta, EE-only, object-only) vs paired oracle ceiling
- 1-shot hindsight planning recovery (readout goal & latent goal; baseline vs residual reuse vs soft-gated vs oracle)
- Test-time Failure-Mode Detector Probe (latent-only vs latent+proprio, AUROC, selective risk-coverage, soft gating)

Runs in `VLM_PYTHON` (`/data2/noah/envs/sam3/bin/python`) with pure PyTorch + NumPy + transformers.
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vpvla.provenance import file_digest

from .disturbances import HORIZONS, REGIMES
from .jepa_models import (
    ALL_PROBE_FEATURES,
    BACKBONE_MODEL_IDS,
    LATENT_PROBE_FEATURES,
    FactualJEPAPredictor,
    LogisticGate,
    RidgeReadout,
    crossval_paired_oracle,
    delta_r2_score,
    encode_frames_hf,
    evaluate_failure_probe,
    extract_failure_probe_features,
    extract_readout,
    r2_score,
)
from .storage import save_npz

PREDICTOR_BATCH_SIZE = 256


def build_unpaired_windows(
    z_seq: np.ndarray,
    actions: np.ndarray,
    is_val: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice strictly unpaired sliding `(z_t, a_{t:t+h}, z_{t+h})` transitions split by episode `is_val`."""
    _n_ep, t_plus_1, d_z = z_seq.shape
    t_steps = t_plus_1 - 1
    assert actions.shape[1] == t_steps

    def _collect(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ep_idxs = np.where(mask)[0]
        n_win = t_steps - horizon + 1
        zt = np.empty((len(ep_idxs) * n_win, d_z), dtype=np.float32)
        ac = np.empty((len(ep_idxs) * n_win, horizon, actions.shape[-1]), dtype=np.float32)
        zn = np.empty((len(ep_idxs) * n_win, d_z), dtype=np.float32)
        pos = 0
        for e in ep_idxs:
            for t in range(n_win):
                zt[pos] = z_seq[e, t]
                ac[pos] = actions[e, t : t + horizon]
                zn[pos] = z_seq[e, t + horizon]
                pos += 1
        return zt, ac, zn

    zt_tr, a_tr, zn_tr = _collect(~is_val)
    zt_va, a_va, zn_va = _collect(is_val)
    return zt_tr, a_tr, zn_tr, zt_va, a_va, zn_va


def _read_cache(path: Path, key: list[str]) -> dict[str, np.ndarray] | None:
    """Return cached embeddings if they were made from the inputs and model named by `key`."""
    if not path.is_file():
        return None
    try:
        with np.load(path) as saved:
            if "key" in saved.files and saved["key"].tolist() == key:
                return {name: saved[name] for name in saved.files if name != "key"}
    except (EOFError, ValueError, zipfile.BadZipFile):
        pass
    print(f"[run_eval] {path} is unreadable or was made from other inputs.", flush=True)
    return None


def _load_or_encode_backbone(
    backbone: str,
    *,
    data_dir: Path,
    factual: Any,
    cf_test: Any,
    hindsight: Any,
    input_digests: list[str],
    batch_size: int,
    device: str,
) -> dict[str, np.ndarray]:
    """Encode all RGB arrays with a frozen HF backbone, or reuse embeddings of the same inputs and model."""
    if backbone == "state_oracle":
        return {
            "factual_z": factual["state"].astype(np.float32),
            "cf_z_t": cf_test["state_t"].astype(np.float32),
            "cf_z_obs": cf_test["state_obs"].astype(np.float32),
            "cf_z_cf": cf_test["state_cf"].astype(np.float32),
            "hs_z_t": hindsight["state_t"].astype(np.float32),
            "hs_z_obs": hindsight["state_obs"].astype(np.float32),
            "hs_z_goal": hindsight["state_goal"].astype(np.float32),
        }

    cache_path = data_dir / f"embeddings_{backbone}.npz"
    key = [BACKBONE_MODEL_IDS[backbone], *input_digests]
    cached = _read_cache(cache_path, key)
    if cached is not None:
        print(f"[run_eval] Loading cached embeddings: {cache_path}", flush=True)
        return cached

    t0 = time.perf_counter()
    print(f"[run_eval] Encoding frames with frozen {backbone} ({BACKBONE_MODEL_IDS[backbone]})...", flush=True)
    embs = {
        "factual_z": encode_frames_hf(factual["rgb"], backbone, batch_size=batch_size, device=device),
        "cf_z_t": encode_frames_hf(cf_test["rgb_t"], backbone, batch_size=batch_size, device=device),
        "cf_z_obs": encode_frames_hf(cf_test["rgb_obs"], backbone, batch_size=batch_size, device=device),
        "cf_z_cf": encode_frames_hf(cf_test["rgb_cf"], backbone, batch_size=batch_size, device=device),
        "hs_z_t": encode_frames_hf(hindsight["rgb_t"], backbone, batch_size=batch_size, device=device),
        "hs_z_obs": encode_frames_hf(hindsight["rgb_obs"], backbone, batch_size=batch_size, device=device),
        "hs_z_goal": encode_frames_hf(hindsight["rgb_goal"], backbone, batch_size=batch_size, device=device),
    }
    save_npz(cache_path, {"key": np.array(key), **embs})
    print(
        f"[run_eval] Cached {cache_path} (dim={embs['factual_z'].shape[-1]}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return embs


def _metric_block(
    *,
    z_t: np.ndarray,
    z_true: np.ndarray,
    z_pred: np.ndarray,
    y_t: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    ee_err = np.linalg.norm(y_true[:, :3] - y_pred[:, :3], axis=-1)
    obj_err = np.linalg.norm(y_true[:, 3:6] - y_pred[:, 3:6], axis=-1)
    all_err = np.linalg.norm(y_true - y_pred, axis=-1)
    return {
        "latent_r2": round(r2_score(z_true, z_pred), 4),
        "latent_delta_r2": round(delta_r2_score(z_t, z_true, z_pred), 4),
        "phys_r2": round(r2_score(y_true, y_pred), 4),
        "phys_delta_r2": round(delta_r2_score(y_t, y_true, y_pred), 4),
        "ee_delta_r2": round(delta_r2_score(y_t[:, :3], y_true[:, :3], y_pred[:, :3]), 4),
        "obj_delta_r2": round(delta_r2_score(y_t[:, 3:6], y_true[:, 3:6], y_pred[:, 3:6]), 4),
        "phys_mse": float(np.mean(np.sum((y_true - y_pred) ** 2, axis=-1))),
        "ee_mse": float(np.mean(np.sum((y_true[:, :3] - y_pred[:, :3]) ** 2, axis=-1))),
        "phys_l2_m": round(float(np.mean(all_err)), 5),
        "ee_l2_m": round(float(np.mean(ee_err)), 5),
        "obj_l2_m": round(float(np.mean(obj_err)), 5),
    }


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def evaluate_hindsight_planning(
    *,
    predictor: FactualJEPAPredictor,
    readout: RidgeReadout | None,
    gate_full: LogisticGate | None,
    gate_lat: LogisticGate | None,
    hs_z_t: np.ndarray,
    hs_z_obs: np.ndarray,
    hs_z_goal: np.ndarray,
    hindsight: Any,
    tol_m: float = 0.025,
) -> dict[str, Any]:
    """Evaluate 1-shot hindsight planning recovery across all K candidate actions and all 4 regimes.

    The `*_on_failed` metrics are None when every first attempt reached its goal.
    """
    n_tasks, n_cand, horizon, _ = hindsight["cand_actions"].shape
    state_t = hindsight["state_t"]
    state_obs = hindsight["state_obs"]
    state_goal = hindsight["state_goal"]
    cand_actions = hindsight["cand_actions"]
    cand_states = hindsight["cand_states"]
    nom_idx = hindsight["nom_idx"]
    regime_ids = hindsight["regime_id"]

    y_goal = extract_readout(state_goal)  # (N, 6)
    y_obs = extract_readout(state_obs)  # (N, 6)
    y_cands = extract_readout(cand_states)  # (N, K, 6)

    # Attempt 0: nominal action executed under hidden disturbance u.
    a_nom = cand_actions[np.arange(n_tasks), nom_idx]  # (N, H, 7)
    z_fac_pred = predictor.predict(hs_z_t, a_nom)  # (N, D_z)
    ee_pred_fac = readout.predict(z_fac_pred) if readout is not None else extract_readout(z_fac_pred)

    # Predict outcomes for all N*K candidate actions in one batched pass.
    z_t_rep = np.repeat(hs_z_t, n_cand, axis=0)
    a_cand_flat = cand_actions.reshape(n_tasks * n_cand, horizon, 7)
    z_base_all = predictor.predict(z_t_rep, a_cand_flat).reshape(n_tasks, n_cand, -1)

    residual = (hs_z_obs - z_fac_pred)[:, None, :]  # (N, 1, D_z)
    z_cf_all = z_base_all + residual

    # Soft-gated residual reuse using failure detector trained strictly on counterfactual_test!
    z_gated_full = z_cf_all.copy()
    z_gated_lat = z_cf_all.copy()
    if gate_full is not None or gate_lat is not None:
        a_nom_rep = np.repeat(a_nom, n_cand, axis=0)
        z_obs_rep = np.repeat(hs_z_obs, n_cand, axis=0)
        z_fp_rep = np.repeat(z_fac_pred, n_cand, axis=0)
        st_t_rep = np.repeat(state_t, n_cand, axis=0)
        st_o_rep = np.repeat(state_obs, n_cand, axis=0)
        ee_fp_rep = np.repeat(ee_pred_fac, n_cand, axis=0)
        feats_nk = extract_failure_probe_features(
            z_t=z_t_rep,
            a_fac=a_nom_rep,
            z_obs=z_obs_rep,
            a_cf=a_cand_flat,
            z_pred_fac=z_fp_rep,
            state_t=st_t_rep,
            state_obs=st_o_rep,
            ee_pred_fac=ee_fp_rep,
            horizon=horizon,
        )
        if gate_full is not None:
            w_f = (1.0 - gate_full.predict_proba(feats_nk)).reshape(n_tasks, n_cand, 1).astype(np.float32)
            z_gated_full = z_base_all + w_f * residual
        if gate_lat is not None:
            w_l = (
                (1.0 - gate_lat.predict_proba(feats_nk[:, : len(LATENT_PROBE_FEATURES)]))
                .reshape(n_tasks, n_cand, 1)
                .astype(np.float32)
            )
            z_gated_lat = z_base_all + w_l * residual

    def _to_y(z_nk: np.ndarray) -> np.ndarray:
        if readout is None:
            return extract_readout(z_nk)
        flat_y = readout.predict(z_nk.reshape(n_tasks * n_cand, -1))
        return flat_y.reshape(n_tasks, n_cand, -1)

    y_base_pred = _to_y(z_base_all)
    y_cf_pred = _to_y(z_cf_all)
    y_gated_full_pred = _to_y(z_gated_full)
    y_gated_lat_pred = _to_y(z_gated_lat)

    # Candidate selection under each method (both physical-readout goal AND pure latent goal).
    def _pick(pred_nk: np.ndarray, target_n: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(pred_nk - target_n[:, None, :], axis=-1)
        return np.argmin(d, axis=1)

    picks = {
        "attempt0_nominal": nom_idx,
        "readout_factual_base": _pick(y_base_pred, y_goal),
        "readout_residual_reuse": _pick(y_cf_pred, y_goal),
        "readout_soft_gated_full": _pick(y_gated_full_pred, y_goal),
        "readout_soft_gated_latent": _pick(y_gated_lat_pred, y_goal),
        "latent_factual_base": _pick(z_base_all, hs_z_goal),
        "latent_residual_reuse": _pick(z_cf_all, hs_z_goal),
        "latent_soft_gated_full": _pick(z_gated_full, hs_z_goal),
        "oracle_candidate": _pick(y_cands, y_goal),
    }

    # True physical error of Attempt 0 and every replanned pick.
    err0 = np.linalg.norm(y_obs - y_goal, axis=-1)
    failed0 = err0 > tol_m

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_tasks": int(mask.sum()),
            "n_attempt0_failed": int((mask & failed0).sum()),
            "attempt0_mean_err_m": round(float(err0[mask].mean()), 5) if mask.any() else 0.0,
            "attempt0_success_rate": round(float((err0[mask] <= tol_m).mean()), 4) if mask.any() else 0.0,
            "methods": {},
        }
        m_fail = mask & failed0
        for name, chosen in picks.items():
            y_chosen = y_cands[np.arange(n_tasks), chosen]
            errs = np.linalg.norm(y_chosen - y_goal, axis=-1)
            succ = float((errs[mask] <= tol_m).mean()) if mask.any() else 0.0
            recov = err_red = None
            if m_fail.any():
                recov = round(float((errs[m_fail] <= tol_m).mean()), 4)
                err_red = round(float(1.0 - errs[m_fail].mean() / max(float(err0[m_fail].mean()), 1e-8)), 4)
            out["methods"][name] = {
                "mean_err_m": round(float(errs[mask].mean()), 5) if mask.any() else 0.0,
                "success_rate": round(succ, 4),
                "recovery_rate_on_failed": recov,
                "err_reduction_on_failed": err_red,
            }
        return out

    res: dict[str, Any] = {
        "horizon": int(horizon),
        "tol_m": float(tol_m),
        "overall": _summarize(np.ones(n_tasks, dtype=bool)),
        "per_regime": {},
    }
    for r_id, r_name in enumerate(REGIMES):
        res["per_regime"][r_name] = _summarize(regime_ids == r_id)
    return res


def run_benchmark(
    data_dir: Path,
    out_json: Path,
    *,
    backbones: tuple[str, ...] = ("state_oracle", "dinov2_base", "siglip2_base"),
    horizons: tuple[int, ...] = HORIZONS,
    epochs: int = 60,
    oracle_epochs: int = 50,
    hidden: int = 512,
    batch_size: int = 128,
    device: str | None = None,
    seed: int = 2026,
    hindsight_tol_m: float = 0.025,
) -> dict[str, Any]:
    """Run the complete arXiv:2611.24778 counterfactual JEPA benchmark and write JSON summary."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    inputs = [data_dir / f"{stage}.npz" for stage in ("factual_rollouts", "counterfactual_test", "hindsight_planning")]
    factual, cf_test, hindsight = (np.load(path) for path in inputs)
    input_digests = [file_digest(path) for path in inputs] if set(backbones) & set(BACKBONE_MODEL_IDS) else []
    meta_path = data_dir / "dataset_meta.json"
    dataset_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    cf_horizons = [int(h) for h in cf_test["horizons"]]
    hs_horizon = int(hindsight["horizon"])

    summary: dict[str, Any] = {
        "device": dev,
        "backbones": list(backbones),
        "regimes": list(REGIMES),
        "horizons": list(horizons),
        "probe_feature_names": list(ALL_PROBE_FEATURES),
        "dataset_meta": dataset_meta,
        "config": {
            "seed": seed,
            "epochs": epochs,
            "oracle_epochs": oracle_epochs,
            "hidden": hidden,
            "encode_batch_size": batch_size,
            "predictor_batch_size": PREDICTOR_BATCH_SIZE,
            "hindsight_tol_m": hindsight_tol_m,
        },
        "results": {},
    }

    # Pre-extract ground-truth physical readouts for factual and counterfactual sets.
    is_val = factual["is_val"].astype(bool)
    f_states = factual["state"]
    f_actions = factual["actions"]
    y_fac_tr = extract_readout(f_states[~is_val]).reshape(-1, 6)
    y_fac_va = extract_readout(f_states[is_val]).reshape(-1, 6)

    cf_state_t = cf_test["state_t"]
    cf_state_obs = cf_test["state_obs"]
    cf_state_cf = cf_test["state_cf"]
    cf_y_t = extract_readout(cf_state_t)
    cf_regime_ids = cf_test["regime_id"]

    for b_idx, backbone in enumerate(backbones):
        tb0 = time.perf_counter()
        print(f"\n========== BACKBONE: {backbone} ==========", flush=True)
        embs = _load_or_encode_backbone(
            backbone,
            data_dir=data_dir,
            factual=factual,
            cf_test=cf_test,
            hindsight=hindsight,
            input_digests=input_digests,
            batch_size=batch_size,
            device=dev,
        )
        z_fac = embs["factual_z"]
        d_z = int(z_fac.shape[-1])
        predictor_hidden = min(hidden, max(128, d_z))

        # Fit linear physical readout g_phi(z) -> [ee_xyz, obj_xyz] strictly on unpaired factual frames.
        readout: RidgeReadout | None = None
        readout_info: dict[str, Any] = {"type": "identity_state_slice", "val_r2": 1.0}
        if backbone != "state_oracle":
            z_tr_frames = z_fac[~is_val].reshape(-1, d_z)
            z_va_frames = z_fac[is_val].reshape(-1, d_z)
            readout = RidgeReadout.fit(z_tr_frames, y_fac_tr, z_va_frames, y_fac_va)
            readout_info = {
                "type": "ridge",
                "best_alpha": readout.best_alpha,
                "val_r2": round(readout.val_r2, 4),
            }
            print(
                f"[{backbone}] Ridge physical readout val R^2 = {readout.val_r2:.4f} (alpha={readout.best_alpha})",
                flush=True,
            )

        def _read(z_arr: np.ndarray, ro: RidgeReadout | None = readout) -> np.ndarray:
            return ro.predict(z_arr) if ro is not None else extract_readout(z_arr)

        backbone_res: dict[str, Any] = {
            "embedding_dim": d_z,
            "predictor_hidden": predictor_hidden,
            "readout": readout_info,
            "by_horizon": {},
            "failure_probe_all_horizons": {},
            "hindsight_planning": {},
        }

        # Collect pooled failure-probe features across all horizons AND save the h=hs_horizon predictor & gate.
        pooled_feats: list[np.ndarray] = []
        pooled_yt: list[np.ndarray] = []
        pooled_ytrue: list[np.ndarray] = []
        pooled_ybase: list[np.ndarray] = []
        pooled_ycf: list[np.ndarray] = []
        pooled_reg: list[np.ndarray] = []

        hs_predictor: FactualJEPAPredictor | None = None
        hs_gate_full: LogisticGate | None = None
        hs_gate_lat: LogisticGate | None = None

        for h in horizons:
            if h not in cf_horizons:
                continue
            h_i = cf_horizons.index(h)
            zt_tr, a_tr, zn_tr, zt_va, a_va, zn_va = build_unpaired_windows(z_fac, f_actions, is_val, h)

            pred = FactualJEPAPredictor(
                hidden=predictor_hidden,
                epochs=epochs,
                batch_size=PREDICTOR_BATCH_SIZE,
                device=dev,
                seed=seed + 100 * b_idx + h,
            )
            train_stats = pred.fit(zt_tr, a_tr, zn_tr, zt_va, a_va, zn_va)

            z_t_te = embs["cf_z_t"]
            z_obs_te = embs["cf_z_obs"][:, h_i]
            z_cf_true = embs["cf_z_cf"][:, h_i]
            a_fac_te = cf_test["a_fac"][:, :h]
            a_cf_te = cf_test["a_cf"][:, :h]

            z_cf_pred, z_fac_pred, z_base_pred = pred.predict_counterfactual(z_t_te, a_fac_te, z_obs_te, a_cf_te)
            z_oracle_pred = crossval_paired_oracle(
                z_t_te,
                a_fac_te,
                z_obs_te,
                a_cf_te,
                z_cf_true,
                z_fac_pred=z_fac_pred,
                z_base_cf_pred=z_base_pred,
                folds=2,
                hidden=min(256, max(128, d_z)),
                epochs=oracle_epochs,
                device=dev,
                seed=seed + 500 + h,
            )

            y_true_h = extract_readout(cf_state_cf[:, h_i])
            y_base_h = _read(z_base_pred)
            y_cf_h = _read(z_cf_pred)
            y_oracle_h = _read(z_oracle_pred)
            y_fac_pred_h = _read(z_fac_pred)

            # Evaluate overall + per-regime metrics.
            per_regime_metrics: dict[str, Any] = {}
            for r_id, r_name in enumerate(REGIMES):
                m = cf_regime_ids == r_id
                per_regime_metrics[r_name] = {
                    "n": int(m.sum()),
                    "factual_baseline": _metric_block(
                        z_t=z_t_te[m],
                        z_true=z_cf_true[m],
                        z_pred=z_base_pred[m],
                        y_t=cf_y_t[m],
                        y_true=y_true_h[m],
                        y_pred=y_base_h[m],
                    ),
                    "residual_reuse": _metric_block(
                        z_t=z_t_te[m],
                        z_true=z_cf_true[m],
                        z_pred=z_cf_pred[m],
                        y_t=cf_y_t[m],
                        y_true=y_true_h[m],
                        y_pred=y_cf_h[m],
                    ),
                    "paired_oracle": _metric_block(
                        z_t=z_t_te[m],
                        z_true=z_cf_true[m],
                        z_pred=z_oracle_pred[m],
                        y_t=cf_y_t[m],
                        y_true=y_true_h[m],
                        y_pred=y_oracle_h[m],
                    ),
                }

            # Failure-mode detector features & per-horizon probe.
            probe_feats = extract_failure_probe_features(
                z_t=z_t_te,
                a_fac=a_fac_te,
                z_obs=z_obs_te,
                a_cf=a_cf_te,
                z_pred_fac=z_fac_pred,
                state_t=cf_state_t,
                state_obs=cf_state_obs[:, h_i],
                ee_pred_fac=y_fac_pred_h,
                horizon=h,
            )
            probe_h = evaluate_failure_probe(
                probe_feats,
                y_t=cf_y_t,
                y_true=y_true_h,
                y_base=y_base_h,
                y_cf=y_cf_h,
                regimes=cf_regime_ids,
            )

            pooled_feats.append(probe_feats)
            pooled_yt.append(cf_y_t)
            pooled_ytrue.append(y_true_h)
            pooled_ybase.append(y_base_h)
            pooled_ycf.append(y_cf_h)
            pooled_reg.append(cf_regime_ids)

            if h == hs_horizon:
                hs_predictor = pred
                # Fit failure gate strictly on counterfactual_test (disjoint from hindsight_planning!).
                err_b = np.linalg.norm(y_true_h - y_base_h, axis=-1)
                err_c = np.linalg.norm(y_true_h - y_cf_h, axis=-1)
                y_hurt = (err_c > err_b).astype(np.int64)
                hs_gate_full = LogisticGate.fit(probe_feats, y_hurt, l2=2.0)
                hs_gate_lat = LogisticGate.fit(probe_feats[:, : len(LATENT_PROBE_FEATURES)], y_hurt, l2=2.0)

            backbone_res["by_horizon"][str(h)] = {
                "train_transitions": len(zt_tr),
                "val_transitions": len(zt_va),
                "factual_val": {k: round(v, 4) for k, v in train_stats.items()},
                "overall": {
                    "factual_baseline": _metric_block(
                        z_t=z_t_te,
                        z_true=z_cf_true,
                        z_pred=z_base_pred,
                        y_t=cf_y_t,
                        y_true=y_true_h,
                        y_pred=y_base_h,
                    ),
                    "residual_reuse": _metric_block(
                        z_t=z_t_te,
                        z_true=z_cf_true,
                        z_pred=z_cf_pred,
                        y_t=cf_y_t,
                        y_true=y_true_h,
                        y_pred=y_cf_h,
                    ),
                    "paired_oracle": _metric_block(
                        z_t=z_t_te,
                        z_true=z_cf_true,
                        z_pred=z_oracle_pred,
                        y_t=cf_y_t,
                        y_true=y_true_h,
                        y_pred=y_oracle_h,
                    ),
                },
                "per_regime": per_regime_metrics,
                "failure_probe": probe_h,
            }
            print(
                f"[{backbone} h={h:2d}] "
                + " | ".join(
                    f"{r[:5]}: base={per_regime_metrics[r]['factual_baseline']['phys_delta_r2']:+.2f} "
                    f"cf={per_regime_metrics[r]['residual_reuse']['phys_delta_r2']:+.2f} "
                    f"ora={per_regime_metrics[r]['paired_oracle']['phys_delta_r2']:+.2f}"
                    for r in REGIMES
                ),
                flush=True,
            )

        # Pooled failure-mode detector across all 4 horizons.
        if pooled_feats:
            backbone_res["failure_probe_all_horizons"] = evaluate_failure_probe(
                np.concatenate(pooled_feats, axis=0),
                y_t=np.concatenate(pooled_yt, axis=0),
                y_true=np.concatenate(pooled_ytrue, axis=0),
                y_base=np.concatenate(pooled_ybase, axis=0),
                y_cf=np.concatenate(pooled_ycf, axis=0),
                regimes=np.concatenate(pooled_reg, axis=0),
                groups=np.tile(np.arange(len(cf_y_t)), len(pooled_feats)),
            )
            fp = backbone_res["failure_probe_all_horizons"]
            print(
                f"[{backbone} PROBE all-h] AUROC(hurt): lat={fp['latent_only_probe']['auroc_reuse_hurts']:.3f} "
                f"full={fp['full_probe']['auroc_reuse_hurts']:.3f} | "
                f"delta-R2: base={fp['overall_base_delta_r2']:.3f} cf={fp['overall_cf_delta_r2']:.3f} "
                f"soft_gated={fp['full_probe']['soft_gated_delta_r2']:.3f}",
                flush=True,
            )

        # 1-shot hindsight planning recovery evaluation at h = hs_horizon.
        if hs_predictor is not None:
            hs_res = evaluate_hindsight_planning(
                predictor=hs_predictor,
                readout=readout,
                gate_full=hs_gate_full,
                gate_lat=hs_gate_lat,
                hs_z_t=embs["hs_z_t"],
                hs_z_obs=embs["hs_z_obs"],
                hs_z_goal=embs["hs_z_goal"],
                hindsight=hindsight,
                tol_m=hindsight_tol_m,
            )
            backbone_res["hindsight_planning"] = hs_res
            ov = hs_res["overall"]["methods"]
            print(
                f"[{backbone} HINDSIGHT h={hs_horizon}] recovery: "
                f"base={_percent(ov['readout_factual_base']['recovery_rate_on_failed'])} "
                f"cf={_percent(ov['readout_residual_reuse']['recovery_rate_on_failed'])} "
                f"gated={_percent(ov['readout_soft_gated_full']['recovery_rate_on_failed'])} "
                f"ora={_percent(ov['oracle_candidate']['recovery_rate_on_failed'])}",
                flush=True,
            )

        backbone_res["wall_seconds"] = round(time.perf_counter() - tb0, 2)
        summary["results"][backbone] = backbone_res

    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[run_eval] Complete in {summary['wall_seconds']:.1f}s -> {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate counterfactual JEPA stress-test.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with collected .npz files.")
    parser.add_argument("--out", type=Path, required=True, help="Path for output results_summary.json.")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["state_oracle", "dinov2_base", "siglip2_base"],
        choices=["state_oracle", "dinov2_base", "siglip2_base"],
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--oracle-epochs", type=int, default=50)
    parser.add_argument(
        "--hidden",
        type=int,
        default=512,
        help="Largest predictor width. The width used is at most max(128, embedding size), so 128 for state_oracle.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help=f"Images per batch for the frozen encoders. The predictor always uses {PREDICTOR_BATCH_SIZE}.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--hindsight-tol-m", type=float, default=0.025)
    args = parser.parse_args(argv)

    run_benchmark(
        args.data_dir,
        args.out,
        backbones=tuple(args.backbones),
        epochs=args.epochs,
        oracle_epochs=args.oracle_epochs,
        hidden=args.hidden,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        hindsight_tol_m=args.hindsight_tol_m,
    )


if __name__ == "__main__":
    main()
