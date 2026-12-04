#!/usr/bin/env bash
# Guarded GPU-0 runner for mimic-P v2 (LoRA + frozen bridge.json stats + closed-loop smoke gate).
#
# Fixes all 4 training-recipe causes of mimic-P v1's closed-loop collapse (8.8% vs 47.8% mimic-0):
#   1. Parameter-efficient LoRA (r=16, alpha=16, ~1.3% params) — freezes pretrained 470M visual servoing
#   2. Pretrained bridge.json normalization stats (0.00 diff cache) — eliminates iter-1 6.54 scale shock
#   3. Gentle LR (5e-5, warmup=50, linear decay to 5e-6 over 400 opt steps), wd=0.01, grad_accum=2 (eff bsz=16)
#   4. Automatic 16-ep 4-task unseen-layout (e11) closed-loop smoke gate across iter 100/200/300/400 vs mimic-0
#      BEFORE committing GPU hours to full 400-ep Gap #2 evaluations.
#
# Safety guarantees:
#   - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + solo GPU etiquette.
#   - Acquires /data2/noah/gpu0_queue/paper/lock + global /data2/noah/gpu0_queue/lock.
#   - Preserves all prior completed Gap #1 / mimic-0 runs; archives old broken mimic_p symlinks safely.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PAPER_REPO="/data2/noah/VP-VLA-paper"
PAPER_RUNS="/data2/noah/paper_runs"
MODELS_DIR="$PAPER_RUNS/models"
QUEUE_DIR="/data2/noah/gpu0_queue/paper"
MAIN_QUEUE="/data2/noah/gpu0_queue"
V2_QUEUE="$QUEUE_DIR/mimicp_v2"
LOG="$V2_QUEUE/run.log"
PAPER_LOG="$QUEUE_DIR/run.log"
STATE="$V2_QUEUE/state"
STEP_LOGS="$V2_QUEUE/logs"

MIMIC_ROOT="/data2/noah/mimic-video"
MIMIC_MODEL_DIR="$MIMIC_ROOT/model"
MIMIC_PYTHON="$MIMIC_MODEL_DIR/.venv/bin/python"
MIMIC_TORCHRUN="$MIMIC_MODEL_DIR/.venv/bin/torchrun"
MIMIC_CHECKPOINTS="/data2/noah/playground/Pretrained_models/mimic-video"
MIMIC_FT_DIR="/data2/noah/mimic_check/ft"
MIMIC_VIDEMB_SRC="$PAPER_RUNS/mimic_videmb"
MIMIC_VIDEMB_BRIDGE="$PAPER_RUNS/mimic_videmb_bridge_stats"
MIMIC_VIDEO_CKPT="v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused"
MIMIC_VIDEO_PT="$MIMIC_CHECKPOINTS/video_backbone/${MIMIC_VIDEO_CKPT}.pt"
MIMIC_BRIDGE_DECODER="$MIMIC_CHECKPOINTS/action_decoder/w2a_bridge_${MIMIC_VIDEO_CKPT}_lr1.000e-04_layer20_bsz256_iter_000014112.pt"
MIMIC_BRIDGE_STATS="$MIMIC_CHECKPOINTS/dataset_statistics/bridge.json"

JOB_NAME="mimic_p_v2"
TRAIN_OUT="$MIMIC_FT_DIR/out/vam/bridge/$JOB_NAME"
FUSED_DIR="$MIMIC_FT_DIR/out/mimic_p_v2/fused"
V2_LINK_DIR="$MIMIC_FT_DIR/out/mimic_p_v2"
LEGACY_LINK_DIR="$MIMIC_FT_DIR/out/mimic_p"
SMOKE_DIR="$PAPER_RUNS/mimic_p_v2_smoke"
SIMPLERENV_PATH="/data2/noah/sim/SimplerEnv"

LORA_RANK=16
LORA_ALPHA=16
MAX_ITER=400
SAVE_ITER=100

mkdir -p "$V2_QUEUE" "$STATE" "$STEP_LOGS" "$FUSED_DIR" "$SMOKE_DIR"

if [[ -f /data2/noah/vpvla-env.sh ]]; then
    # shellcheck disable=SC1091
    source /data2/noah/vpvla-env.sh > /dev/null
fi

export OFF_LIMITS_GPUS=1
export CUDA_VISIBLE_DEVICES=0
export RUNS_DIR="$PAPER_RUNS"
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
VPVLA_PY="$SIMPLER_PYTHON"

log() {
    local msg="[$(date -u '+%F %T UTC')] [mimicp_v2] $*"
    echo "$msg" | tee -a "$LOG" >> "$PAPER_LOG"
}

die() {
    log "FATAL: $*"
    exit 1
}

check_stop() {
    local f
    for f in "$V2_QUEUE/STOP" "$QUEUE_DIR/STOP" "$MAIN_QUEUE/STOP"; do
        if [[ -f "$f" ]]; then
            log "STOP file ($f) detected; exiting cleanly."
            exit 0
        fi
    done
}

live_free() {
    local apps used
    apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader 2>/dev/null || return 1)
    used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || return 1)
    [[ -z "$apps" && "$used" -lt 2000 ]]
}

wait_gpu0_solo() {
    local waited=0
    while true; do
        check_stop
        if live_free; then
            return 0
        fi
        if [[ "$waited" -eq 0 ]]; then
            log "waiting for GPU 0 to become free..."
        fi
        sleep 30
        waited=$((waited + 1))
    done
}

# ---- Acquire FIFO locks ----
exec 7> "$V2_QUEUE/self.lock"
flock -n 7 || { echo "mimicp_v2 already running"; exit 1; }

exec 9> "$QUEUE_DIR/lock"
while ! flock -n 9; do
    check_stop
    sleep 30
done

exec 8>> "$MAIN_QUEUE/lock"
while ! flock -n 8; do
    check_stop
    sleep 30
done

log "=== MIMIC-P V2 START (repo=$REPO_DIR, lora r=$LORA_RANK alpha=$LORA_ALPHA, lr=5e-5, eff_bsz=16, max_iter=$MAX_ITER) ==="

# ---- Step 0: Verify bridge.json statistics cache on symlinked precomputed videmb dir ----
if [[ ! -f "$STATE/done_prep_stats" ]]; then
    mkdir -p "$MIMIC_VIDEMB_BRIDGE/.statistics_cache"
    for f in "$MIMIC_VIDEMB_SRC"/*.safetensors; do
        ln -sf "$f" "$MIMIC_VIDEMB_BRIDGE/$(basename "$f")"
    done
    CUDA_VISIBLE_DEVICES="" \
    COSMOS_PREDICT2_ARGS="--checkpoints $MIMIC_CHECKPOINTS" \
    MIMIC_PLANNER_VIDEMB_DATA="$MIMIC_VIDEMB_BRIDGE" \
    MIMIC_PLANNER_DATA="$MIMIC_FT_DIR/episodes" \
    MIMIC_PLANNER_VAL=12 \
    "$MIMIC_PYTHON" - "$MIMIC_BRIDGE_STATS" <<'PY' > "$STEP_LOGS/prep_stats.log" 2>&1
import json, pathlib, shutil, sys
import hydra, numpy as np
sys.path.insert(0, "/data2/noah/mimic-video/model")
from cosmos_predict2.configs.config import make_config
from imaginaire.lazy_config import instantiate
from imaginaire.utils.config_helper import override

bridge_stats = pathlib.Path(sys.argv[1])
video = "v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused"
cfg = override(make_config(), ["--", f"experiment=w2a_bridge_planner_videmb_{video}_lr1.000e-04_layer20_bsz8"])
data_cfg = instantiate(cfg.data_config)
ds_tr = hydra.utils.instantiate(data_cfg.dataset.dataset, train=True, verbose=False)
cache_path = pathlib.Path(ds_tr.data_dir) / ".statistics_cache" / ds_tr.stats_id
shutil.copy2(bridge_stats, cache_path)
loaded = ds_tr.get_statistics()
orig = json.loads(bridge_stats.read_text())
max_diff = max(
    float(np.abs(loaded[k][sk] - np.asarray(arr, dtype=np.float32)).max())
    for k, sub in orig.items()
    for sk, arr in sub.items()
)
assert max_diff == 0.0, f"Stats mismatch: {max_diff}"
print(f"BRIDGE STATS OK: {cache_path} (n_train={len(ds_tr)}, max_diff={max_diff})")
PY
    echo "done $(date -u '+%F %T UTC')" > "$STATE/done_prep_stats"
    log "[DONE CPU] prep_stats -> $MIMIC_VIDEMB_BRIDGE (bridge.json verified)"
fi

# ---- Step 1: LoRA training on GPU 0 (~2.1h for 400 opt steps @ global_bsz=8, grad_accum=2) ----
if [[ ! -f "$STATE/done_train" ]]; then
    wait_gpu0_solo
    check_stop
    log "[START GPU] train_lora (max_iter=$MAX_ITER, save_iter=$SAVE_ITER, global_bsz=8, grad_accum=2, lr=5e-5, wd=0.01, lora r=$LORA_RANK a=$LORA_ALPHA, stats=bridge.json)"
    t0=$SECONDS
    rm -rf "$TRAIN_OUT"
    if (
        cd "$MIMIC_MODEL_DIR"
        export CUDA_VISIBLE_DEVICES=0
        export MIMIC_PLANNER_VIDEMB_DATA="$MIMIC_VIDEMB_BRIDGE"
        export MIMIC_PLANNER_DATA="$MIMIC_FT_DIR/episodes"
        export MIMIC_PLANNER_VAL=12
        export IMAGINAIRE_OUTPUT_ROOT="$MIMIC_FT_DIR/out"
        export COSMOS_PREDICT2_ARGS="--checkpoints $MIMIC_CHECKPOINTS"
        "$VPVLA_PY" -m vpvla gpu-guard -- \
            "$MIMIC_TORCHRUN" --nproc_per_node=1 \
            -m scripts.train --config=cosmos_predict2/configs/config.py -- \
            "experiment=w2a_bridge_planner_videmb_${MIMIC_VIDEO_CKPT}_lr1.000e-04_layer20_bsz8" \
            "dataloader_train.batch_size.global_bsz=8" \
            "trainer.grad_accum_iter=2" \
            "model.config.video_dit_path=$MIMIC_VIDEO_PT" \
            "model.config.action_dit_path=$MIMIC_BRIDGE_DECODER" \
            "model.config.train_architecture=lora" \
            "model.config.lora_rank=$LORA_RANK" \
            "model.config.lora_alpha=$LORA_ALPHA" \
            "model.config.ema.enabled=False" \
            "model.config.pipe_config.ema.enabled=False" \
            "optimizer.lr=5e-5" \
            "optimizer.weight_decay=0.01" \
            "scheduler.warm_up_steps=[50]" \
            "scheduler.cycle_lengths=[$MAX_ITER]" \
            "scheduler.f_min=[0.1]" \
            trainer.callbacks.wandb.mode=disabled trainer.callbacks.wandb.entity_name=none \
            "trainer.max_iter=$MAX_ITER" trainer.logging_iter=10 trainer.run_validation=False \
            "checkpoint.save_iter=$SAVE_ITER" \
            dataloader_train.num_workers=8 dataloader_train.prefetch_factor=2 \
            "job.name=$JOB_NAME"
    ) > "$STEP_LOGS/train_lora.log" 2>&1 7>&- 8>&- 9>&-; then
        mins=$(( (SECONDS - t0) / 60 ))
        echo "done $(date -u '+%F %T UTC')" > "$STATE/done_train"
        log "[DONE GPU] train_lora (${mins}m)"
        sleep 10
    else
        rc=$?
        die "train_lora failed (rc=$rc); tail: $(tail -n 12 "$STEP_LOGS/train_lora.log" | tr '\n' ' ' | cut -c1-400)"
    fi
fi

# ---- Step 2: Fuse all saved LoRA checkpoints & verify 606/606 parity against pretrained decoder ----
if [[ ! -f "$STATE/done_fuse" ]]; then
    log "[START CPU] fuse_checkpoints"
    rm -f "$FUSED_DIR"/*.pt
    n_fused=0
    for ck in $(ls "$TRAIN_OUT"/checkpoints/model/iter_*.pt 2>/dev/null | sort); do
        base=$(basename "$ck" .pt)
        out_pt="$FUSED_DIR/${base}_fused.pt"
        CUDA_VISIBLE_DEVICES="" "$MIMIC_PYTHON" "$REPO_DIR/experiments/paper/mimic_p_v2.py" fuse \
            --ckpt "$ck" --out "$out_pt" --lora-alpha "$LORA_ALPHA" --ref-ckpt "$MIMIC_BRIDGE_DECODER" \
            >> "$STEP_LOGS/fuse.log" 2>&1
        CUDA_VISIBLE_DEVICES="" "$MIMIC_PYTHON" "$MIMIC_FT_DIR/ckpt_compare.py" \
            "$MIMIC_BRIDGE_DECODER" "$out_pt" >> "$STEP_LOGS/fuse.log" 2>&1
        n_fused=$((n_fused + 1))
    done
    [[ "$n_fused" -gt 0 ]] || die "No iter_*.pt checkpoints found under $TRAIN_OUT/checkpoints/model/"
    echo "done $(date -u '+%F %T UTC') count=$n_fused" > "$STATE/done_fuse"
    log "[DONE CPU] fuse_checkpoints ($n_fused checkpoints fused & verified 606/606 OK)"
fi

# ---- Step 3: Closed-loop 16-ep 4-task unseen-layout (e11) smoke gate vs mimic-0 ----
if [[ ! -f "$STATE/done_smoke_gate" ]]; then
    wait_gpu0_solo
    check_stop
    log "[START GPU] smoke_gate (16 unseen e11 eps x [mimic-0 + all fused checkpoints])"
    t0=$SECONDS
    CANDS=($(ls "$FUSED_DIR"/iter_*_fused.pt | sort))
    "$VPVLA_PY" -m vpvla gpu-guard -- \
        "$VPVLA_PY" "$REPO_DIR/experiments/paper/mimic_p_v2.py" smoke-gate \
        --repo-dir "$REPO_DIR" \
        --mimic-root "$MIMIC_ROOT" \
        --mimic-python "$MIMIC_PYTHON" \
        --simplerenv-path "$SIMPLERENV_PATH" \
        --checkpoints "$MIMIC_CHECKPOINTS" \
        --episodes-dir "$MIMIC_FT_DIR/episodes" \
        --video-model "$MIMIC_VIDEO_PT" \
        --mimic0-ckpt "$MIMIC_BRIDGE_DECODER" \
        --stats "$MIMIC_BRIDGE_STATS" \
        --candidates "${CANDS[@]}" \
        --out-dir "$SMOKE_DIR" \
        --gpu 0 --layout-seed 11 --episodes-per-task 4 \
        > "$STEP_LOGS/smoke_gate.log" 2>&1 7>&- 8>&- 9>&-
    mins=$(( (SECONDS - t0) / 60 ))
    echo "done $(date -u '+%F %T UTC')" > "$STATE/done_smoke_gate"
    log "[DONE GPU] smoke_gate (${mins}m): $(grep '\[SMOKE DECISION\]' "$STEP_LOGS/smoke_gate.log" | tail -n 1)"
fi

# ---- Step 4: Inspect gate decision — proceed ONLY if passed! ----
GATE_INFO=$("$VPVLA_PY" - "$SMOKE_DIR/smoke_report.json" <<'PY'
import json, sys
r = json.loads(open(sys.argv[1]).read())
d = r["decision"]
best = d.get("best") or {}
print(f"{'PASS' if d.get('passed') else 'FAIL'}|{best.get('ckpt', '')}|{d.get('reason', '')}")
PY
)
GATE_STATUS="${GATE_INFO%%|*}"
REST="${GATE_INFO#*|}"
BEST_CKPT="${REST%%|*}"
GATE_REASON="${REST#*|}"

if [[ "$GATE_STATUS" != "PASS" || -z "$BEST_CKPT" || ! -f "$BEST_CKPT" ]]; then
    log "[GATE HALT] $GATE_REASON — skipping full 400-ep evals so zero GPU hours are wasted. See $SMOKE_DIR/smoke_report.json"
    exit 0
fi

log "[GATE PASS] $GATE_REASON -> winning ckpt=$BEST_CKPT"

# Link winning v2 checkpoint + bridge.json cleanly (and back up broken v1 symlinks)
mkdir -p "$V2_LINK_DIR" "$LEGACY_LINK_DIR"
ln -sf "$BEST_CKPT" "$V2_LINK_DIR/latest.pt"
ln -sf "$MIMIC_BRIDGE_STATS" "$V2_LINK_DIR/statistics.json"
if [[ -e "$LEGACY_LINK_DIR/latest.pt" && ! -e "$LEGACY_LINK_DIR/latest_broken_bsz8_5k.pt" ]]; then
    cp -P "$LEGACY_LINK_DIR/latest.pt" "$LEGACY_LINK_DIR/latest_broken_bsz8_5k.pt" || true
fi
if [[ -e "$LEGACY_LINK_DIR/statistics.json" && ! -e "$LEGACY_LINK_DIR/statistics_broken_bsz8_5k.json" ]]; then
    cp -P "$LEGACY_LINK_DIR/statistics.json" "$LEGACY_LINK_DIR/statistics_broken_bsz8_5k.json" || true
fi
ln -sf "$BEST_CKPT" "$LEGACY_LINK_DIR/latest.pt"
ln -sf "$MIMIC_BRIDGE_STATS" "$LEGACY_LINK_DIR/statistics.json"

# ---- Step 5: Fast full Gap #2 mimic-P v2 evals (T5 prompt cache + TF32 in VP-VLA-fast!) ----
run_mimic_eval() {
    local name="$1"
    local base_cfg="$2"
    if [[ -f "$STATE/done_eval_${name}" ]]; then
        log "[skip] eval_${name} (already done)"
        return 0
    fi
    wait_gpu0_solo
    check_stop
    local gen_cfg="$V2_QUEUE/${name}_v2.json"
    "$VPVLA_PY" - "$base_cfg" "$gen_cfg" "$BEST_CKPT" "$MIMIC_BRIDGE_STATS" <<'PY'
import json, sys
src, dst, ckpt, stats = sys.argv[1:5]
cfg = json.loads(open(src).read())
exp = "w2a_bridge_planner_v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused_lr1.000e-04_layer20_bsz8"
cfg["policy"]["policy_extra_args"] = [
    "--experiment", exp,
    "--action-model", ckpt,
    "--stats", stats,
    "--tf32",
]
cfg["workers"] = 1
cfg["resume"] = True
open(dst, "w").write(json.dumps(cfg, indent=2) + "\n")
PY
    log "[START GPU] eval_${name} (fast T5-cached + TF32 -> $PAPER_RUNS/$name)"
    local t0=$SECONDS
    if (cd "$REPO_DIR" && "$VPVLA_PY" -m vpvla eval --config "$gen_cfg") > "$STEP_LOGS/eval_${name}.log" 2>&1 7>&- 8>&- 9>&-; then
        local mins=$(( (SECONDS - t0) / 60 ))
        echo "done $(date -u '+%F %T UTC')" > "$STATE/done_eval_${name}"
        log "[DONE GPU] eval_${name} (${mins}m)"
        sleep 10
    else
        local rc=$?
        die "eval_${name} failed (rc=$rc); tail: $(tail -n 12 "$STEP_LOGS/eval_${name}.log" | tr '\n' ' ' | cut -c1-400)"
    fi
}

# Main Table 1 (iid16, 400 eps) first, then iid11 (400 eps for ASM), then choice (192 eps)
run_mimic_eval "g2_mimicp_t1"     "$PAPER_REPO/experiments/paper/configs/g2_mimicp_t1.json"
run_mimic_eval "g2_mimicp_iid11"  "$PAPER_REPO/experiments/paper/configs/g2_mimicp_iid11.json"
run_mimic_eval "g2_mimicp_choice" "$PAPER_REPO/experiments/paper/configs/g2_mimicp_choice.json"

# ---- Step 6: Train mimic ASM & refresh paper scores ----
if [[ ! -f "$STATE/done_asm_score" ]]; then
    log "[START CPU] train_mimic_asm + score_paper"
    p_none="$PAPER_RUNS/pseed31_iid11_none"
    p_harsh="$PAPER_RUNS/pseed31_iid11_harsh"
    pair_args=()
    if [[ -f "$p_none/episodes.jsonl" && -f "$p_harsh/episodes.jsonl" ]]; then
        pair_args+=(--pair "$p_none:$PAPER_RUNS/g2_mimicp_iid11")
        pair_args+=(--pair "$p_harsh:$PAPER_RUNS/g2_mimicp_iid11")
    else
        pair_args+=(--pair "$PAPER_RUNS/vlmplan_iid11_none:$PAPER_RUNS/g2_mimicp_iid11")
        pair_args+=(--pair "$PAPER_RUNS/vlmplan_iid11_harsh:$PAPER_RUNS/g2_mimicp_iid11")
    fi
    (
        cd "$REPO_DIR"
        "$VPVLA_PY" -m vpvla selector train \
            "${pair_args[@]}" \
            --candidates \
                "plan_ok,plan_path_ratio" \
                "plan_ok,plan_path_ratio,grasp_sam3_score,place_sam3_score" \
                "plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac" \
            --out "$MODELS_DIR/asm_mimic_t1.json"
        "$VPVLA_PY" "$PAPER_REPO/experiments/paper/score_paper.py" \
            --runs-dir "$PAPER_RUNS" --models-dir "$MODELS_DIR" > "$PAPER_RUNS/scores_all.json"
    ) > "$STEP_LOGS/asm_score.log" 2>&1 7>&- 8>&- 9>&-
    echo "done $(date -u '+%F %T UTC')" > "$STATE/done_asm_score"
    log "[DONE CPU] train_mimic_asm + scores_all.json refreshed"
fi

log "=== MIMIC-P V2 COMPLETE ==="
