#!/usr/bin/env bash
# Guarded post-Gap-#2 GPU-0 runner for the full VP-VLA optimization sweep + Gap #1 full re-eval
# + mimic-video speed/accuracy benchmark on yilab.
#
# Safety guarantees:
# - Waits on `/data2/noah/gpu0_queue/paper/lock` so it NEVER runs until BOTH Gap #2 and the
#   queued solo VLA-PL energy re-run have finished cleanly.
# - Runs out of its own checkout (`/data2/noah/VP-VLA-fast`) and writes to `/data2/noah/paper_runs_fast`,
#   leaving `/data2/noah/VP-VLA-paper` and `/data2/noah/paper_runs` 100% intact for before/after comparison.
# - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + solo GPU etiquette.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FAST_RUNS="${FAST_RUNS_DIR:-/data2/noah/paper_runs_fast}"
BASE_RUNS="${BASE_RUNS_DIR:-/data2/noah/paper_runs}"
MODELS_DIR="$FAST_RUNS/models"
OPT_CFGS="$FAST_RUNS/configs"
SWEEP_PROFILE="$FAST_RUNS/winning_profile.json"

QUEUE_DIR="${QUEUE_DIR:-/data2/noah/gpu0_queue/paper}"
FAST_QUEUE="$QUEUE_DIR/fast_opt"
LOG="$FAST_QUEUE/run.log"
STATE="$FAST_QUEUE/state"
STEP_LOGS="$FAST_QUEUE/logs"
LOCK_FILE="$QUEUE_DIR/lock"

mkdir -p "$FAST_RUNS" "$MODELS_DIR" "$OPT_CFGS" "$FAST_QUEUE" "$STATE" "$STEP_LOGS"

if [[ -f /data2/noah/vpvla-env.sh ]]; then
    # shellcheck disable=SC1091
    source /data2/noah/vpvla-env.sh > /dev/null
fi

export OFF_LIMITS_GPUS=1
export CUDA_VISIBLE_DEVICES=0
export RUNS_DIR="$FAST_RUNS"
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
export MIMIC_PYTHON="${MIMIC_PYTHON:-/data2/noah/mimic-video/model/.venv/bin/python}"
export MIMIC_CHECKPOINTS="${MIMIC_CHECKPOINTS:-/data2/noah/playground/Pretrained_models/mimic-video}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
VPVLA_PY="$SIMPLER_PYTHON"
MIMIC_ROOT="${MIMIC_ROOT:-/data2/noah/mimic-video}"

log() {
    local msg="[$(date -u '+%F %T UTC')] [fast_opt] $*"
    echo "$msg" | tee -a "$LOG"
}

check_stop() {
    if [[ -f "$FAST_QUEUE/STOP" || -f "$QUEUE_DIR/STOP" || -f /data2/noah/gpu0_queue/STOP ]]; then
        log "STOP file detected; exiting cleanly before next step."
        exit 0
    fi
}

wait_gpu0_solo() {
    local waited=0
    while true; do
        check_stop
        local mem
        mem="$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
        local apps
        apps="$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]' || true)"
        if [[ "$apps" -eq 0 && "$mem" -lt 2000 ]]; then
            return 0
        fi
        if (( waited % 300 == 0 )); then
            log "Waiting for GPU 0 to be idle (apps=$apps, mem=${mem}MiB, waited=${waited}s)"
        fi
        sleep 30
        waited=$((waited + 30))
    done
}

run_step() {
    local step="$1"
    shift
    if [[ -f "$STATE/${step}.done" ]]; then
        log "[SKIP] $step (already done)"
        return 0
    fi
    check_stop
    wait_gpu0_solo
    local t0
    t0="$(date +%s)"
    log "[START] $step"
    "$@" > "$STEP_LOGS/${step}.log" 2>&1
    local dur=$(( ($(date +%s) - t0) / 60 ))
    touch "$STATE/${step}.done"
    log "[DONE] $step (${dur}m)"
}

log "QUEUED (pid=$$): waiting for paper queue lock ($LOCK_FILE)"
exec 9>"$LOCK_FILE"
flock 9
log "ACQUIRED lock; starting post-Gap-#2 optimization sweep + full Gap #1 re-eval + mimic benchmark"

# 1. Verify Landlock GPU guard before touching GPU 0
"$VPVLA_PY" -m vpvla.runner.gpu_guard --check >> "$LOG" 2>&1

# 2. Apply reversible mimic-video batching + PIL/guidance patch (safe now that Gap #2 holds no processes)
run_step patch_mimic_video \
    "$VPVLA_PY" "$REPO_DIR/experiments/paper/patches/apply_mimic_video_fast_patch.py" --mimic-root "$MIMIC_ROOT" --apply

# 3. 64-ep Pareto sweep (enforces <= 1.0 pp accuracy budget) & materialize optimized Gap #1 configs
run_step sweep_64ep \
    "$VPVLA_PY" "$REPO_DIR/experiments/paper/sweep_optimizations.py" \
        --out-profile "$SWEEP_PROFILE" \
        --out-configs-dir "$OPT_CFGS" \
        --base-configs-dir "$REPO_DIR/experiments/paper/configs" \
        --models-dir "$MODELS_DIR" \
        --selector-path "$BASE_RUNS/models/asm_unified_seen.json" \
        --workers 4 --mimic-workers 4 --max-drop-pp 1.0

# 4. Full Gap #1 ASM-training splits (iid11 + harder/paper) on the optimized stack
for cfg in \
    vlmplan_iid11_none \
    vlmplan_iid11_harsh \
    miss_iid11_none \
    vlapl_iid11 \
    g1_vlmplan_harder_paper_none \
    vlmplan_harder_paper_harsh \
    vlapl_harder_paper; do
    run_step "train_${cfg}" "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/${cfg}.json"
done

# 5. Refit TwoModelASM on the optimized training splits (seen + task-free T5)
run_step fit_asm_fast \
    bash -c "
        '$VPVLA_PY' -m vpvla selector train \
            --pair '$FAST_RUNS/vlmplan_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/vlmplan_iid11_harsh:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/miss_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/g1_vlmplan_harder_paper_none:$FAST_RUNS/vlapl_harder_paper' \
            --pair '$FAST_RUNS/vlmplan_harder_paper_harsh:$FAST_RUNS/vlapl_harder_paper' \
            --candidates \
                'plan_ok,plan_path_ratio' \
                'plan_ok,plan_path_ratio,grasp_sam3_score,place_sam3_score' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
            --out '$MODELS_DIR/asm_unified_seen.json'
        '$VPVLA_PY' -m vpvla selector train \
            --no-task-columns \
            --pair '$FAST_RUNS/vlmplan_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/vlmplan_iid11_harsh:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/miss_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/g1_vlmplan_harder_paper_none:$FAST_RUNS/vlapl_harder_paper' \
            --pair '$FAST_RUNS/vlmplan_harder_paper_harsh:$FAST_RUNS/vlapl_harder_paper' \
            --candidates \
                'plan_ok,plan_path_ratio' \
                'plan_ok,plan_path_ratio,grasp_sam3_score,place_sam3_score' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
            --out '$MODELS_DIR/asm_unified_t5.json'
        # Rich depth-roughness & geometry ASM (#3: fixes harsh_x2 blind spot via grouped 10-fold CV)
        '$VPVLA_PY' -m vpvla selector train \
            --pair '$FAST_RUNS/vlmplan_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/vlmplan_iid11_harsh:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/miss_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/g1_vlmplan_harder_paper_none:$FAST_RUNS/vlapl_harder_paper' \
            --pair '$FAST_RUNS/vlmplan_harder_paper_harsh:$FAST_RUNS/vlapl_harder_paper' \
            --candidates \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,place_depth_roughness_rel' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,grasp_depth_spread,grasp_grip_margin,pregrasp_corridor_points' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness,place_depth_roughness,grasp_sam3_score,place_sam3_score' \
            --out '$MODELS_DIR/asm_rich_seen.json'
        '$VPVLA_PY' -m vpvla selector train \
            --no-task-columns \
            --pair '$FAST_RUNS/vlmplan_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/vlmplan_iid11_harsh:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/miss_iid11_none:$FAST_RUNS/vlapl_iid11' \
            --pair '$FAST_RUNS/g1_vlmplan_harder_paper_none:$FAST_RUNS/vlapl_harder_paper' \
            --pair '$FAST_RUNS/vlmplan_harder_paper_harsh:$FAST_RUNS/vlapl_harder_paper' \
            --candidates \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,place_depth_roughness_rel' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,grasp_depth_spread,grasp_grip_margin,pregrasp_corridor_points' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness,place_depth_roughness,grasp_sam3_score,place_sam3_score' \
            --out '$MODELS_DIR/asm_rich_t5.json'
    "

# 6. Full Gap #1 held-out regimes (T1, T2, T3, T5) + closed-loop Married T1 harsh
for cfg in \
    vlmplan_iid16_none \
    g1_vlmplan_t1_harsh \
    g1_vlmplan_t1_miss \
    vlapl_iid16 \
    vlmplan_words_synonyms_paper_none \
    vlapl_words_synonyms_paper \
    vlmplan_words_attributes_paper_none \
    vlapl_words_attributes_paper \
    vlmplan_words_order_paper_none \
    vlapl_words_order_paper \
    vlmplan_words_reasoning_paper_none \
    vlapl_words_reasoning_paper \
    vlmplan_harder_iid17_none \
    g1_vlmplan_t3_harsh \
    vlapl_harder_iid17 \
    vlmplan_novel_iid18_none \
    vlapl_novel_iid18 \
    g1_closed_loop_married_t1_harsh; do
    run_step "eval_${cfg}" "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/${cfg}.json"
done

# 7. Solo-GPU NVML energy suite (idle baseline + workers=1 exclusive GPU 0)
run_step energy_idle \
    "$VPVLA_PY" -m vpvla energy-idle --gpu 0 --seconds 60 --settle 10 --out "$FAST_RUNS/idle_power.json"

for cfg in \
    g1_energy_null_t1 \
    g1_energy_vlmplan_t1_clean \
    g1_energy_vlapl_t1_clean \
    g1_energy_married_t1_clean \
    g1_energy_married_t1_harsh; do
    run_step "energy_${cfg}" "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/${cfg}.json"
done

# 8. mimic-0 and mimic-P speed/accuracy benchmark (64-ep iid16[0:16], batched workers=4)
run_step bench_mimic0_64 \
    "$VPVLA_PY" -c "
import json
from pathlib import Path
from vpvla.config import EvalConfig, MachineConfig
from vpvla.runner import run_eval
data = json.loads(Path('$OPT_CFGS/g2_mimic0_t1.json').read_text())
data['name'] = 'fast_bench_mimic0_t1_64'
data['episode_range'] = [0, 16]
run_eval(EvalConfig.from_dict(data), MachineConfig.resolve())
"

if [[ -f "$OPT_CFGS/g2_mimicp_t1.json" ]]; then
    run_step bench_mimicp_64 \
        "$VPVLA_PY" -c "
import json
from pathlib import Path
from vpvla.config import EvalConfig, MachineConfig
from vpvla.runner import run_eval
data = json.loads(Path('$OPT_CFGS/g2_mimicp_t1.json').read_text())
ckpt = data.get('policy', {}).get('policy_extra_args', [])
data['name'] = 'fast_bench_mimicp_t1_64'
data['episode_range'] = [0, 16]
run_eval(EvalConfig.from_dict(data), MachineConfig.resolve())
" || log "NOTE: bench_mimicp_64 skipped or checkpoint not present"
fi

# 9. Reviewer-defense & major research ablations (#1 escalation, #2 per-subtask T5, #3 rich ASM harsh_x2, #7 monodepth, #8 mimic)
run_step ablation_t1_miss_monodepth \
    "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/ablation_t1_miss_monodepth.json"

for cfg in \
    ablation_escalate_t1_harsh \
    ablation_escalate_t3_harsh \
    ablation_energy_escalate_t1_harsh \
    ablation_per_subtask_t5_harsh \
    ablation_per_subtask_t5_miss \
    ablation_vlmplan_t1_harsh_x2; do
    run_step "$cfg" "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/${cfg}.json"
done

if [[ -f /data2/noah/mimic_check/ft/out/mimic_p/latest.pt ]]; then
    for ctrl in own blank wrong; do
        run_step "ablation_mimicp_ctrl_${ctrl}" \
            "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/ablation_mimicp_ctrl_${ctrl}.json"
    done
    run_step ablation_mimicp_vp_choice \
        "$VPVLA_PY" -m vpvla eval --config "$OPT_CFGS/ablation_mimicp_vp_choice.json"
else
    log "NOTE: mimic-P checkpoint not found yet; skipping mimic-P shortcut & mimic-VP eval ablations"
fi

# Export visual-prompted mimic-VP demos from planner recordings when available
if [[ -d /data2/noah/marriage/demos ]]; then
    run_step ablation_mimicvp_export \
        "$MIMIC_PYTHON" -m vpvla demos export-mimic \
            /data2/noah/marriage/demos \
            --out "$FAST_RUNS/mimic_vp_demos" \
            --embeddings "$FAST_RUNS/mimic_vp_emb.npz" \
            --checkpoints "$MIMIC_CHECKPOINTS" \
            --t5-device cpu \
            --limit 240 \
            --visual-prompts || log "NOTE: mimic-VP export skipped"
fi

# 10. Score complete fast Gap #1 results + ablation summary + Rich ASM harsh_x2 + Lagrangian Energy Pareto curves
run_step score_fast \
    "$VPVLA_PY" -c "
import json, subprocess
from pathlib import Path
from vpvla.analysis import Run, offline_asm_eval, offline_energy_pareto
from vpvla.controllers.selector import TwoModelASM

subprocess.run(
    ['$VPVLA_PY', '$REPO_DIR/experiments/paper/score_paper.py', '--runs-dir', '$FAST_RUNS', '--out', '$FAST_RUNS/scores_fast.json'],
    check=True,
)
ablations = {}
for name in (
    'ablation_t1_miss_monodepth',
    'ablation_escalate_t1_harsh',
    'ablation_escalate_t3_harsh',
    'ablation_energy_escalate_t1_harsh',
    'ablation_per_subtask_t5_harsh',
    'ablation_per_subtask_t5_miss',
    'ablation_vlmplan_t1_harsh_x2',
    'ablation_mimicp_ctrl_own',
    'ablation_mimicp_ctrl_blank',
    'ablation_mimicp_ctrl_wrong',
    'ablation_mimicp_vp_choice',
    'fast_bench_mimic0_t1_64',
    'fast_bench_mimicp_t1_64',
):
    p = Path('$FAST_RUNS') / name
    if (p / 'episodes.jsonl').is_file():
        r = Run.load(p)
        esc = sum(1 for e in r.records if e.controller.get('escalated'))
        ablations[name] = {
            'episodes': len(r.records),
            'success_pct': round(100.0 * r.success_rate(), 1),
            'mean_seconds': round(sum(e.wall_seconds for e in r.records) / max(len(r.records), 1), 2),
            'escalated_episodes': esc,
        }
Path('$FAST_RUNS/ablations_summary.json').write_text(json.dumps(ablations, indent=2) + '\n', encoding='utf-8')

# Offline Rich ASM vs Standard ASM on harsh_x2 + Lagrangian Energy Pareto curves
pareto_out = {}
models = Path('$MODELS_DIR')
if (models / 'asm_unified_seen.json').is_file() and (models / 'asm_rich_seen.json').is_file():
    asm_std = TwoModelASM.load(models / 'asm_unified_seen.json')
    asm_rich = TwoModelASM.load(models / 'asm_rich_seen.json')
    vlapl = Run.load(Path('$FAST_RUNS') / 'vlapl_iid16')
    for label, pname in (
        ('T1_clean', 'vlmplan_iid16_none'),
        ('T1_harsh', 'g1_vlmplan_t1_harsh'),
        ('T1_harsh_x2', 'ablation_vlmplan_t1_harsh_x2'),
        ('T1_miss', 'g1_vlmplan_t1_miss'),
    ):
        pp = Path('$FAST_RUNS') / pname
        if not (pp / 'episodes.jsonl').is_file():
            continue
        pr = Run.load(pp)
        s_std = offline_asm_eval(pr, vlapl, asm_std)
        s_rich = offline_asm_eval(pr, vlapl, asm_rich)
        pareto_out[label] = {
            'vlmplan_pct': round(100.0 * s_std['planner_rate'], 1),
            'vlapl_pct': round(100.0 * s_std['policy_rate'], 1),
            'std_asm_pct': round(100.0 * s_std['asm_rate'], 1),
            'rich_asm_pct': round(100.0 * s_rich['asm_rate'], 1),
            'oracle_pct': round(100.0 * s_std['oracle_rate'], 1),
            'std_planner_share_pct': round(100.0 * s_std['planner_share'], 1),
            'rich_planner_share_pct': round(100.0 * s_rich['planner_share'], 1),
            'rich_energy_pareto': offline_energy_pareto(pr, vlapl, asm_rich),
        }
Path('$FAST_RUNS/pareto_and_rich_asm.json').write_text(json.dumps(pareto_out, indent=2) + '\n', encoding='utf-8')
print(json.dumps(ablations, indent=2))
"

log "=== ALL FAST OPTIMIZATION SWEEP + FULL GAP #1 RE-EVAL + MIMIC + ABLATIONS COMPLETE ==="
