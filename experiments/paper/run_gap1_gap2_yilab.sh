#!/usr/bin/env bash
# Turnkey guarded GPU-0 queue launcher on yilab for Gap #1 (Unified Married System)
# and Gap #2 (mimic-video cross-architecture generality).
#
# Rules enforced:
# - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + GPU 1 watchdog.
# - Queue etiquette: holds /data2/noah/gpu0_queue/lock, waits before every GPU step until
#   GPU 0 has no compute apps (< 2 GB) AND (/data2/noah/gpu_usage.csv last 3 samples show
#   no other user, OR 15 consecutive free minutes).
# - Safe stop/resume: touch $QUEUE_DIR/STOP or /data2/noah/gpu0_queue/STOP to pause cleanly
#   before the next step. Every vpvla eval runs with --resume and per-step done markers.
# - Zero writes to /: sources /data2/noah/vpvla-env.sh so all caches stay under /data2/noah.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CFG_DIR="$REPO_DIR/experiments/paper/configs"
PAPER_RUNS="${PAPER_RUNS_DIR:-/data2/noah/paper_runs}"
LEGACY_DIR="${LEGACY_RUNS_DIR:-/data2/noah/selector_dev}"
MODELS_DIR="$PAPER_RUNS/models"

QUEUE_DIR="${QUEUE_DIR:-/data2/noah/gpu0_queue/paper}"
MAIN_QUEUE="${MAIN_QUEUE:-/data2/noah/gpu0_queue}"
LOG="$QUEUE_DIR/run.log"
STATE="$QUEUE_DIR/state"
STEP_LOGS="$QUEUE_DIR/logs"

mkdir -p "$PAPER_RUNS" "$MODELS_DIR" "$QUEUE_DIR" "$STATE" "$STEP_LOGS"

if [[ -f /data2/noah/vpvla-env.sh ]]; then
    # shellcheck disable=SC1091
    source /data2/noah/vpvla-env.sh > /dev/null
fi

export OFF_LIMITS_GPUS=1
export RUNS_DIR="$PAPER_RUNS"
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
export MIMIC_PYTHON="${MIMIC_PYTHON:-/data2/noah/mimic-video/model/.venv/bin/python}"
export MIMIC_CHECKPOINTS="${MIMIC_CHECKPOINTS:-/data2/noah/playground/Pretrained_models/mimic-video}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

VPVLA_PY="$SIMPLER_PYTHON"
MIMIC_MODEL_DIR="${MIMIC_MODEL_DIR:-/data2/noah/mimic-video/model}"
MIMIC_FT_DIR="${MIMIC_FT_DIR:-/data2/noah/mimic_check/ft}"
MIMIC_VIDEO_CKPT="v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused"
MIMIC_BRIDGE_DECODER="$MIMIC_CHECKPOINTS/action_decoder/w2a_bridge_${MIMIC_VIDEO_CKPT}_lr1.000e-04_layer20_bsz256_iter_000014112.pt"
MIMIC_VIDEMB_DIR="$PAPER_RUNS/mimic_videmb"
MIMIC_OUT_LINK_DIR="$MIMIC_FT_DIR/out/mimic_p"
MIMIC_TRAIN_OUT="$MIMIC_FT_DIR/out/vam/bridge/mimic_p"

log() {
    local msg="[$(date -u '+%F %T UTC')] $*"
    echo "$msg" | tee -a "$LOG"
}

die() {
    local why="$*"
    log "FAILED: $why"
    echo "$why" > "$QUEUE_DIR/FAILED"
    exit 1
}

check_disk() {
    local pct
    pct=$(df --output=pcent /data2 | tail -1 | tr -dc '0-9')
    if [[ "$pct" -ge 90 ]]; then
        die "/data2 is ${pct}% full (>= 90%)"
    fi
}

pause_if_stop() {
    local label="$1"
    local f
    for f in "$QUEUE_DIR/STOP" "$MAIN_QUEUE/STOP"; do
        if [[ -f "$f" ]]; then
            log "STOP file ($f): paused before $label (remove it and re-run start.sh to resume)"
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

log_clear() {
    [[ -f /data2/noah/gpu_usage.csv ]] || return 1
    tail -n 12 /data2/noah/gpu_usage.csv | /usr/bin/python3 -c '
import csv, datetime as dt, sys
rows = [r for r in csv.reader(sys.stdin) if len(r) >= 5 and r[1] == "0"][-3:]
if len(rows) < 3:
    sys.exit(1)
t = dt.datetime.strptime(rows[-1][0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
if (dt.datetime.now(dt.timezone.utc) - t).total_seconds() > 720:
    sys.exit(1)
users = {p.split(":")[0] for r in rows for p in (r[5] if len(r) > 5 else "").split(";") if p}
sys.exit(0 if users <= {"noah"} else 1)'
}

our_eval_running() {
    pgrep -u "$(id -un)" -f 'planner/experiments/[a-z_]+[.]sh|vpvla[.]runner[.]worker' > /dev/null 2>&1
}

wait_gpu() {
    local label="$1"
    local streak=0 said=0 t0=$SECONDS
    while true; do
        pause_if_stop "$label"
        if ! our_eval_running && live_free; then
            streak=$((streak + 1))
            if log_clear || [[ "$streak" -ge 15 ]]; then
                WAITED=$(( (SECONDS - t0) / 60 ))
                return 0
            fi
        else
            streak=0
        fi
        if [[ "$said" -eq 0 ]]; then
            log "waiting for GPU 0 to be free before $label"
            said=1
        fi
        sleep 60
    done
}

# Run a direct GPU command (videmb / torchrun) with Landlock GPU guard + GPU 1 pmon watchdog.
run_gpu_guarded_direct() {
    local step_id="$1"
    local step_log="$2"
    shift 2
    local touched="$STEP_LOGS/${step_id}.GPU1_TOUCHED"
    rm -f "$touched"
    local me
    me=$(id -un)

    (
        set +e
        while true; do
            ours=$(nvidia-smi pmon -c 1 -i 1 2>/dev/null | awk '$2 ~ /^[0-9]+$/ { print $2 }' | while read -r p; do
                if [[ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" == "$me" ]]; then
                    echo "$p"
                fi
            done)
            if [[ -n "$ours" ]]; then
                touch "$touched"
                exit 0
            fi
            sleep 3
        done
    ) &
    local watch_pid=$!

    setsid "$@" > "$step_log" 2>&1 8>&- 9>&- &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if [[ -e "$touched" ]]; then
            kill -TERM -- -"$pid" 2>/dev/null || true
            sleep 5
            kill -KILL -- -"$pid" 2>/dev/null || true
            kill "$watch_pid" 2>/dev/null || true
            return 99
        fi
        sleep 2
    done
    local rc=0
    wait "$pid" || rc=$?
    kill "$watch_pid" 2>/dev/null || true
    wait "$watch_pid" 2>/dev/null || true
    [[ ! -e "$touched" ]] || return 99
    return "$rc"
}

run_cpu_step() {
    local id="$1"
    shift
    if [[ -f "$STATE/done_$id" ]]; then
        log "[skip] $id (already done)"
        return 0
    fi
    check_disk
    pause_if_stop "$id"
    log "[START CPU] $id"
    local t0=$SECONDS
    local step_log="$STEP_LOGS/${id}.out"
    if "$@" > "$step_log" 2>&1 8>&- 9>&-; then
        local mins=$(( (SECONDS - t0) / 60 ))
        echo "done $(date -u '+%F %T UTC')" > "$STATE/done_$id"
        log "[DONE CPU] $id (${mins}m)"
    else
        local rc=$?
        die "CPU step $id failed (exit $rc); tail: $(tail -n 12 "$step_log" | tr '\n' ' ' | cut -c1-400)"
    fi
}

run_gpu_eval() {
    local id="$1"
    local cfg_file="$2"
    if [[ -f "$STATE/done_$id" ]]; then
        log "[skip] $id (already done)"
        return 0
    fi
    check_disk
    WAITED=0
    wait_gpu "$id"
    pause_if_stop "$id"
    log "[START GPU] $id (waited ${WAITED}m)"
    local t0=$SECONDS
    local step_log="$STEP_LOGS/${id}.out"
    if (cd "$REPO_DIR" && "$VPVLA_PY" -m vpvla eval --config "$cfg_file" --resume) > "$step_log" 2>&1 8>&- 9>&-; then
        local mins=$(( (SECONDS - t0) / 60 ))
        echo "done $(date -u '+%F %T UTC')" > "$STATE/done_$id"
        log "[DONE GPU] $id (${mins}m)"
        sleep 15
    else
        local rc=$?
        die "GPU eval $id failed (exit $rc); tail: $(tail -n 12 "$step_log" | tr '\n' ' ' | cut -c1-400)"
    fi
}

import_legacy_runs() {
    local run_name dst_dir
    for run_name in \
        vlmplan_iid11_none vlmplan_iid11_harsh miss_iid11_none vlmplan_harder_paper_harsh \
        vlmplan_iid16_none vlmplan_words_synonyms_paper_none vlmplan_words_attributes_paper_none \
        vlmplan_words_order_paper_none vlmplan_words_reasoning_paper_none \
        vlmplan_harder_iid17_none vlmplan_novel_iid18_none \
        vlapl_iid11 vlapl_harder_paper vlapl_iid16 \
        vlapl_words_synonyms_paper vlapl_words_attributes_paper vlapl_words_order_paper vlapl_words_reasoning_paper \
        vlapl_harder_iid17 vlapl_novel_iid18 \
        vla31_iid16 pseed31_iid16_harsh pseed31_iid11_none pseed31_iid11_harsh; do
        dst_dir="$PAPER_RUNS/$run_name"
        if [[ -f "$dst_dir/episodes.jsonl" ]]; then
            echo "[exists] $run_name"
            continue
        fi
        if [[ -d "$LEGACY_DIR/$run_name" ]]; then
            echo "[import] $run_name"
            "$VPVLA_PY" -m vpvla import-legacy "$LEGACY_DIR/$run_name" "$dst_dir" --name "$run_name"
        else
            echo "[warn] legacy run not found: $LEGACY_DIR/$run_name"
        fi
    done
}

train_unified_asms() {
    cd "$REPO_DIR"
    "$VPVLA_PY" -m vpvla selector train \
        --pair "$PAPER_RUNS/vlmplan_iid11_none:$PAPER_RUNS/vlapl_iid11" \
        --pair "$PAPER_RUNS/vlmplan_iid11_harsh:$PAPER_RUNS/vlapl_iid11" \
        --pair "$PAPER_RUNS/miss_iid11_none:$PAPER_RUNS/vlapl_iid11" \
        --pair "$PAPER_RUNS/g1_vlmplan_harder_paper_none:$PAPER_RUNS/vlapl_harder_paper" \
        --pair "$PAPER_RUNS/vlmplan_harder_paper_harsh:$PAPER_RUNS/vlapl_harder_paper" \
        --candidates \
            "plan_ok,plan_path_ratio" \
            "plan_ok,plan_path_ratio,grasp_sam3_score,place_sam3_score" \
            "plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac" \
        --out "$MODELS_DIR/asm_unified_seen.json"

    "$VPVLA_PY" -m vpvla selector train \
        --no-task-columns \
        --pair "$PAPER_RUNS/vlmplan_iid11_none:$PAPER_RUNS/vlapl_iid11" \
        --pair "$PAPER_RUNS/vlmplan_iid11_harsh:$PAPER_RUNS/vlapl_iid11" \
        --pair "$PAPER_RUNS/miss_iid11_none:$PAPER_RUNS/vlapl_iid11" \
        --pair "$PAPER_RUNS/g1_vlmplan_harder_paper_none:$PAPER_RUNS/vlapl_harder_paper" \
        --pair "$PAPER_RUNS/vlmplan_harder_paper_harsh:$PAPER_RUNS/vlapl_harder_paper" \
        --candidates \
            "plan_ok,plan_path_ratio" \
            "plan_ok,plan_path_ratio,grasp_sam3_score,place_sam3_score" \
            "plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac" \
        --out "$MODELS_DIR/asm_unified_t5.json"
}

run_energy_idle() {
    local id="g1_energy_idle"
    if [[ -f "$STATE/done_$id" && -s "$PAPER_RUNS/idle_power.json" ]]; then
        log "[skip] $id (already done)"
        return 0
    fi
    check_disk
    WAITED=0
    wait_gpu "$id"
    pause_if_stop "$id"
    log "[START GPU] $id (waited ${WAITED}m)"
    local step_log="$STEP_LOGS/${id}.out"
    if (cd "$REPO_DIR" && "$VPVLA_PY" -m vpvla energy-idle --gpu 0 --seconds 60 --settle 10 --out "$PAPER_RUNS/idle_power.json") > "$step_log" 2>&1 8>&- 9>&-; then
        echo "done $(date -u '+%F %T UTC')" > "$STATE/done_$id"
        log "[DONE GPU] $id"
    else
        local rc=$?
        die "$id failed (exit $rc)"
    fi
}

run_mimic_videmb() {
    local id="g2_mimic_videmb"
    if [[ -f "$STATE/done_$id" && -s "$PAPER_RUNS/mimic_emb.json" ]]; then
        log "[skip] $id (already done)"
        return 0
    fi
    check_disk
    WAITED=0
    wait_gpu "$id"
    pause_if_stop "$id"
    log "[START GPU] $id (precomputing video latents for 240 planner episodes; waited ${WAITED}m)"
    local t0=$SECONDS
    local step_log="$STEP_LOGS/${id}.out"
    mkdir -p "$MIMIC_VIDEMB_DIR"
    if (
        cd "$MIMIC_MODEL_DIR"
        CUDA_VISIBLE_DEVICES=0 COSMOS_PREDICT2_ARGS="--checkpoints $MIMIC_CHECKPOINTS" \
            run_gpu_guarded_direct "$id" "$step_log" \
            "$VPVLA_PY" -m vpvla gpu-guard -- \
            "$MIMIC_PYTHON" "$MIMIC_FT_DIR/videmb_precompute.py" \
            --episodes "$MIMIC_FT_DIR/episodes" \
            --out "$MIMIC_VIDEMB_DIR" \
            --checkpoints "$MIMIC_CHECKPOINTS" \
            --report "$PAPER_RUNS/mimic_emb.json"
    ); then
        grep -q "EMBEDDINGS OK" "$step_log" || die "$id finished without EMBEDDINGS OK"
        local mins=$(( (SECONDS - t0) / 60 ))
        echo "done $(date -u '+%F %T UTC')" > "$STATE/done_$id"
        log "[DONE GPU] $id (${mins}m)"
        sleep 15
    else
        local rc=$?
        die "$id failed (exit $rc); tail: $(tail -n 12 "$step_log" | tr '\n' ' ' | cut -c1-400)"
    fi
}

run_mimic_train() {
    local id="g2_mimic_train"
    if [[ -f "$STATE/done_$id" && -f "$MIMIC_OUT_LINK_DIR/latest.pt" && -f "$MIMIC_OUT_LINK_DIR/statistics.json" ]]; then
        log "[skip] $id (already done)"
        return 0
    fi
    check_disk
    WAITED=0
    wait_gpu "$id"
    pause_if_stop "$id"
    log "[START GPU] $id (5000 iters, global_bsz=8, precomputed videmb; waited ${WAITED}m)"
    local t0=$SECONDS
    local step_log="$STEP_LOGS/${id}.out"
    rm -rf "$MIMIC_TRAIN_OUT"
    if (
        cd "$MIMIC_MODEL_DIR"
        export CUDA_VISIBLE_DEVICES=0
        export MIMIC_PLANNER_VIDEMB_DATA="$MIMIC_VIDEMB_DIR"
        export MIMIC_PLANNER_DATA="$MIMIC_FT_DIR/episodes"
        export MIMIC_PLANNER_VAL=12
        export IMAGINAIRE_OUTPUT_ROOT="$MIMIC_FT_DIR/out"
        export COSMOS_PREDICT2_ARGS="--checkpoints $MIMIC_CHECKPOINTS"
        run_gpu_guarded_direct "$id" "$step_log" \
            "$VPVLA_PY" -m vpvla gpu-guard -- \
            "$MIMIC_MODEL_DIR/.venv/bin/torchrun" --nproc_per_node=1 \
            -m scripts.train --config=cosmos_predict2/configs/config.py -- \
            "experiment=w2a_bridge_planner_videmb_${MIMIC_VIDEO_CKPT}_lr1.000e-04_layer20_bsz8" \
            "dataloader_train.batch_size.global_bsz=8" \
            "model.config.video_dit_path=$MIMIC_CHECKPOINTS/video_backbone/${MIMIC_VIDEO_CKPT}.pt" \
            "model.config.action_dit_path=$MIMIC_BRIDGE_DECODER" \
            trainer.callbacks.wandb.mode=disabled trainer.callbacks.wandb.entity_name=none \
            trainer.max_iter=5000 trainer.logging_iter=10 trainer.run_validation=False \
            checkpoint.save_iter=2500 \
            dataloader_train.num_workers=8 dataloader_train.prefetch_factor=2 \
            job.name=mimic_p
    ); then
        local ckpt_file stats_file
        ckpt_file=$(ls "$MIMIC_TRAIN_OUT"/checkpoints/model/iter_*.pt 2>/dev/null | sort | tail -n 1 || true)
        stats_file=$(ls "$MIMIC_VIDEMB_DIR"/.statistics_cache/* 2>/dev/null | head -n 1 || true)
        if [[ -z "$stats_file" ]]; then
            stats_file=$(ls "$MIMIC_FT_DIR"/episodes/.statistics_cache/* 2>/dev/null | head -n 1 || true)
        fi
        [[ -f "$ckpt_file" ]] || die "$id: no model checkpoint under $MIMIC_TRAIN_OUT/checkpoints/model/"
        [[ -f "$stats_file" ]] || die "$id: no dataset statistics cache found"

        # Verify checkpoint keys/shapes match released decoder
        "$MIMIC_PYTHON" "$MIMIC_FT_DIR/ckpt_compare.py" "$MIMIC_BRIDGE_DECODER" "$ckpt_file" >> "$step_log" 2>&1
        grep -q "CHECKPOINT OK" "$step_log" || die "$id: ckpt_compare.py did not report CHECKPOINT OK"

        mkdir -p "$MIMIC_OUT_LINK_DIR"
        ln -sf "$ckpt_file" "$MIMIC_OUT_LINK_DIR/latest.pt"
        ln -sf "$stats_file" "$MIMIC_OUT_LINK_DIR/statistics.json"

        local mins=$(( (SECONDS - t0) / 60 ))
        echo "done $(date -u '+%F %T UTC') ckpt=$ckpt_file" > "$STATE/done_$id"
        log "[DONE GPU] $id (${mins}m -> $ckpt_file)"
        sleep 15
    else
        local rc=$?
        die "$id failed (exit $rc); tail: $(tail -n 15 "$step_log" | tr '\n' ' ' | cut -c1-400)"
    fi
}

train_mimic_asm() {
    cd "$REPO_DIR"
    local p_none="$PAPER_RUNS/pseed31_iid11_none"
    local p_harsh="$PAPER_RUNS/pseed31_iid11_harsh"
    local pair_args=()
    if [[ -f "$p_none/episodes.jsonl" && -f "$p_harsh/episodes.jsonl" ]]; then
        pair_args+=(--pair "$p_none:$PAPER_RUNS/g2_mimicp_iid11")
        pair_args+=(--pair "$p_harsh:$PAPER_RUNS/g2_mimicp_iid11")
    else
        pair_args+=(--pair "$PAPER_RUNS/vlmplan_iid11_none:$PAPER_RUNS/g2_mimicp_iid11")
        pair_args+=(--pair "$PAPER_RUNS/vlmplan_iid11_harsh:$PAPER_RUNS/g2_mimicp_iid11")
    fi
    "$VPVLA_PY" -m vpvla selector train \
        "${pair_args[@]}" \
        --candidates \
            "plan_ok,plan_path_ratio" \
            "plan_ok,plan_path_ratio,grasp_sam3_score,place_sam3_score" \
            "plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac" \
        --out "$MODELS_DIR/asm_mimic_t1.json"
}

score_snapshot() {
    local out_json="$1"
    cd "$REPO_DIR"
    "$VPVLA_PY" "$REPO_DIR/experiments/paper/score_paper.py" \
        --runs-dir "$PAPER_RUNS" \
        --models-dir "$MODELS_DIR" > "$out_json"
}

# ---- Acquire per-queue lock and global gpu0_queue lock ----
exec 9> "$QUEUE_DIR/lock"
flock -n 9 || { echo "Paper queue is already running ($QUEUE_DIR/lock)"; exit 1; }
[[ ! -f "$QUEUE_DIR/FAILED" ]] || { log "Not started: FAILED file present ($(cat "$QUEUE_DIR/FAILED"))"; exit 1; }

exec 8>> "$MAIN_QUEUE/lock"
while ! flock -n 8; do
    pause_if_stop "waiting for global gpu0_queue lock"
    log "waiting for global gpu0_queue lock ($MAIN_QUEUE/lock)"
    sleep 120
done

log "=== PAPER QUEUE START (pid=$$, repo=$REPO_DIR, head=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)) ==="

# ---- Preflight ----
cd "$REPO_DIR"
"$VPVLA_PY" -m vpvla gpu-guard -- true || die "gpu-guard check failed"
[[ -e "$REPO_DIR/playground" ]] || die "missing $REPO_DIR/playground symlink"
[[ -f "/data2/noah/marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt" ]] || die "missing VLA-PL checkpoint"
[[ -d "$MIMIC_CHECKPOINTS" ]] || die "missing MIMIC_CHECKPOINTS ($MIMIC_CHECKPOINTS)"
log "Preflight OK (OFF_LIMITS_GPUS=$OFF_LIMITS_GPUS, MIMIC_CHECKPOINTS=$MIMIC_CHECKPOINTS)"

# ---- Step 1: Import legacy runs ----
run_cpu_step "import_legacy" import_legacy_runs

# ---- Step 2: Gap #1 missing planner cells ----
run_gpu_eval "g1_vlmplan_t1_harsh" "$CFG_DIR/g1_vlmplan_t1_harsh.json"
run_gpu_eval "g1_vlmplan_t1_miss" "$CFG_DIR/g1_vlmplan_t1_miss.json"
run_gpu_eval "g1_vlmplan_t3_harsh" "$CFG_DIR/g1_vlmplan_t3_harsh.json"
run_gpu_eval "g1_vlmplan_harder_paper_none" "$CFG_DIR/g1_vlmplan_harder_paper_none.json"

# ---- Step 3: Gap #1 Unified ASM training ----
run_cpu_step "g1_train_asm" train_unified_asms

# ---- Step 4: Gap #1 closed-loop verification & NVML GPU energy ----
run_gpu_eval "g1_closed_loop_married_t1_harsh" "$CFG_DIR/g1_closed_loop_married_t1_harsh.json"
run_energy_idle
run_gpu_eval "g1_energy_null_t1" "$CFG_DIR/g1_energy_null_t1.json"
run_gpu_eval "g1_energy_vlmplan_t1_clean" "$CFG_DIR/g1_energy_vlmplan_t1_clean.json"
run_gpu_eval "g1_energy_vlapl_t1_clean" "$CFG_DIR/g1_energy_vlapl_t1_clean.json"
run_gpu_eval "g1_energy_married_t1_clean" "$CFG_DIR/g1_energy_married_t1_clean.json"
run_gpu_eval "g1_energy_married_t1_harsh" "$CFG_DIR/g1_energy_married_t1_harsh.json"

# ---- Intermediate Gap #1 score report ----
run_cpu_step "score_after_gap1" score_snapshot "$PAPER_RUNS/scores_gap1.json"
log "=== GAP #1 COMPLETE (scores -> $PAPER_RUNS/scores_gap1.json) ==="

# ---- Step 5: Gap #2 mimic-video ----
if [[ "${SKIP_GAP2:-0}" != "1" ]]; then
    run_gpu_eval "g2_mimic0_t1" "$CFG_DIR/g2_mimic0_t1.json"
    run_gpu_eval "g2_mimic0_choice" "$CFG_DIR/g2_mimic0_choice.json"
    run_mimic_videmb
    run_mimic_train
    run_gpu_eval "g2_mimicp_iid11" "$CFG_DIR/g2_mimicp_iid11.json"
    run_cpu_step "g2_train_asm_mimic" train_mimic_asm
    run_gpu_eval "g2_mimicp_t1" "$CFG_DIR/g2_mimicp_t1.json"
    run_gpu_eval "g2_mimicp_choice" "$CFG_DIR/g2_mimicp_choice.json"
    run_gpu_eval "g2_closed_loop_mimic_asm_t1_harsh" "$CFG_DIR/g2_closed_loop_mimic_asm_t1_harsh.json"
fi

# ---- Final score report ----
run_cpu_step "score_final" score_snapshot "$PAPER_RUNS/scores_all.json"
log "=== ALL DONE (scores -> $PAPER_RUNS/scores_all.json) ==="
