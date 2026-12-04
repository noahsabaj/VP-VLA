#!/usr/bin/env bash
# Prioritized GPU-0 runner for the final robustness tests + Second Policy (Planner + mimic-0 + ASM)
# roadmap on yilab (Nov 27 - Dec 5), reusing existing verified Gap #1 splits in /data2/noah/paper_runs
# instead of re-running 20+ hours of completed Gap #1 evaluations.
#
# Safety guarantees:
# - GPU 0 ONLY: OFF_LIMITS_GPUS=1 (Landlock kernel guard) + CUDA_VISIBLE_DEVICES=0 + solo GPU check.
# - Writes exclusively to /data2/noah/paper_runs_final; never modifies /data2/noah/paper_runs.
# - Per-step .done resume markers + STOP file support.
#
# Phase C (2026-12-04) adds the planner alone on T5 with harsh and with missing depth. Start the script again to make
# those two runs: the steps that are done are skipped.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_RUNS="${FINAL_RUNS_DIR:-/data2/noah/paper_runs_final}"
BASE_RUNS="${BASE_RUNS_DIR:-/data2/noah/paper_runs}"
MODELS_DIR="$OUT_RUNS/models"
CFGS_DIR="$OUT_RUNS/configs"

QUEUE_DIR="${QUEUE_DIR:-/data2/noah/gpu0_queue/paper}"
FINAL_QUEUE="$QUEUE_DIR/final_tests"
LOG="$FINAL_QUEUE/run.log"
STATE="$FINAL_QUEUE/state"
STEP_LOGS="$FINAL_QUEUE/logs"
LOCK_FILE="$QUEUE_DIR/lock"

mkdir -p "$OUT_RUNS" "$MODELS_DIR" "$CFGS_DIR" "$FINAL_QUEUE" "$STATE" "$STEP_LOGS"

if [[ -f /data2/noah/vpvla-env.sh ]]; then
    # shellcheck disable=SC1091
    source /data2/noah/vpvla-env.sh > /dev/null
fi

export OFF_LIMITS_GPUS=1
export CUDA_VISIBLE_DEVICES=0
export RUNS_DIR="$OUT_RUNS"
export SIMPLER_PYTHON="${SIMPLER_PYTHON:-/data2/noah/envs/simpler_env/bin/python}"
export MIMIC_PYTHON="${MIMIC_PYTHON:-/data2/noah/mimic-video/model/.venv/bin/python}"
export MIMIC_CHECKPOINTS="${MIMIC_CHECKPOINTS:-/data2/noah/playground/Pretrained_models/mimic-video}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
VPVLA_PY="$SIMPLER_PYTHON"
VLAPL_CKPT="${VLAPL_CKPT:-/data2/noah/marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt}"

log() {
    local msg="[$(date -u '+%F %T UTC')] [final_tests] $*"
    echo "$msg" | tee -a "$LOG"
}

check_stop() {
    if [[ -f "$FINAL_QUEUE/STOP" || -f "$QUEUE_DIR/STOP" || -f /data2/noah/gpu0_queue/STOP ]]; then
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

log "QUEUED (pid=$$): waiting for GPU 0 lock ($LOCK_FILE)"
exec 9>"$LOCK_FILE"
flock 9
log "ACQUIRED lock; starting final robustness tests + Planner + mimic-0 routing suite"

# 1. Verify Landlock GPU guard before touching GPU 0
"$VPVLA_PY" -m vpvla.runner.gpu_guard --check >> "$LOG" 2>&1

# 2. Fit Rich depth-roughness ASM models directly from existing verified /data2/noah/paper_runs splits (CPU, <5s)
run_step fit_rich_asm_from_base \
    bash -c "
        cp -f '$BASE_RUNS/models/asm_unified_seen.json' '$MODELS_DIR/asm_unified_seen.json'
        cp -f '$BASE_RUNS/models/asm_unified_t5.json' '$MODELS_DIR/asm_unified_t5.json'
        '$VPVLA_PY' -m vpvla selector train \
            --pair '$BASE_RUNS/vlmplan_iid11_none:$BASE_RUNS/vlapl_iid11' \
            --pair '$BASE_RUNS/vlmplan_iid11_harsh:$BASE_RUNS/vlapl_iid11' \
            --pair '$BASE_RUNS/miss_iid11_none:$BASE_RUNS/vlapl_iid11' \
            --pair '$BASE_RUNS/g1_vlmplan_harder_paper_none:$BASE_RUNS/vlapl_harder_paper' \
            --pair '$BASE_RUNS/vlmplan_harder_paper_harsh:$BASE_RUNS/vlapl_harder_paper' \
            --candidates \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,place_depth_roughness_rel' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,grasp_depth_spread,grasp_grip_margin,pregrasp_corridor_points' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness,place_depth_roughness,grasp_sam3_score,place_sam3_score' \
            --out '$MODELS_DIR/asm_rich_seen.json'
        '$VPVLA_PY' -m vpvla selector train \
            --no-task-columns \
            --pair '$BASE_RUNS/vlmplan_iid11_none:$BASE_RUNS/vlapl_iid11' \
            --pair '$BASE_RUNS/vlmplan_iid11_harsh:$BASE_RUNS/vlapl_iid11' \
            --pair '$BASE_RUNS/miss_iid11_none:$BASE_RUNS/vlapl_iid11' \
            --pair '$BASE_RUNS/g1_vlmplan_harder_paper_none:$BASE_RUNS/vlapl_harder_paper' \
            --pair '$BASE_RUNS/vlmplan_harder_paper_harsh:$BASE_RUNS/vlapl_harder_paper' \
            --candidates \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,place_depth_roughness_rel' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,grasp_depth_spread,grasp_grip_margin,pregrasp_corridor_points' \
                'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness,place_depth_roughness,grasp_sam3_score,place_sam3_score' \
            --out '$MODELS_DIR/asm_rich_t5.json'
    "

# 3. Materialize exact configs for Phase A (final robustness tests) and Phase B (Second Policy mimic-0 routing)
run_step write_final_configs \
    "$VPVLA_PY" -c "
import json
from pathlib import Path

cfgs_dir = Path('$CFGS_DIR')
models = Path('$MODELS_DIR')
vlapl_ckpt = '$VLAPL_CKPT'

opt_planner = {
    'task_source': 'vlm',
    'target_source': 'camera',
    'planner_seed': 0,
    'planning_time': 0.75,
    'use_screw_precheck': True,
    'fast': True,
}
opt_vlapl = {
    'kind': 'vpvla',
    'ckpt_path': vlapl_ckpt,
    'fast': True,
    'action_stride': 1,
    'sam_refresh_every': 1,
    'handoff_first_look': True,
}

def save(name, obj):
    (cfgs_dir / f'{name}.json').write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')

# A1: Monocular depth completion fallback on missing target depth (T1 iid16, n=400)
save('ablation_t1_miss_monodepth', {
    'name': 'ablation_t1_miss_monodepth',
    'controller': 'planner',
    'suite': 'simpler',
    'layouts': 'iid16',
    'noise': {'depth': 'none', 'rgb': 'none', 'missing_depth': 'target', 'seed': 0},
    'planner': {**opt_planner, 'depth_completion': 'monocular', 'depth_completion_threshold': 0.3},
    'gpu': 0, 'workers': 4, 'save_videos': False, 'resume': True,
})

# A2: Extreme 2x depth noise (T1 iid16, n=400) for Rich ASM depth-roughness evaluation
save('ablation_vlmplan_t1_harsh_x2', {
    'name': 'ablation_vlmplan_t1_harsh_x2',
    'controller': 'planner',
    'suite': 'simpler',
    'layouts': 'iid16',
    'noise': {'depth': 'harsh_x2', 'rgb': 'none', 'missing_depth': 'none', 'seed': 0},
    'planner': dict(opt_planner),
    'gpu': 0, 'workers': 4, 'save_videos': False, 'resume': True,
})

# A3: Online mid-episode Planner->VLA escalation (T1 harsh n=400, T3 harsh n=240)
for name, suite, layouts in [
    ('ablation_escalate_t1_harsh', 'simpler', 'iid16'),
    ('ablation_escalate_t3_harsh', 'harder', {'mode': 'iid', 'seed': 17, 'episodes': 48}),
]:
    save(name, {
        'name': name,
        'controller': 'selector',
        'suite': suite,
        'layouts': layouts,
        'noise': {'depth': 'harsh', 'rgb': 'none', 'missing_depth': 'none', 'seed': 0},
        'planner': dict(opt_planner),
        'policy': dict(opt_vlapl),
        'selector_path': str(models / 'asm_rich_seen.json'),
        'escalate_on_failure': True,
        'escalate_margin': 0.25,
        'gpu': 0, 'workers': 4, 'save_videos': False, 'resume': True,
    })

# A4: Per-subtask routing on unseen novel tasks T5 (harsh n=384, missing depth n=384)
for name, depth, miss in [
    ('ablation_per_subtask_t5_harsh', 'harsh', 'none'),
    ('ablation_per_subtask_t5_miss', 'none', 'target'),
]:
    save(name, {
        'name': name,
        'controller': 'selector',
        'suite': 'novel',
        'layouts': {'mode': 'iid', 'seed': 18, 'episodes': 48},
        'noise': {'depth': depth, 'rgb': 'none', 'missing_depth': miss, 'seed': 0},
        'planner': dict(opt_planner),
        'policy': dict(opt_vlapl),
        'selector_path': str(models / 'asm_rich_t5.json'),
        'escalate_on_failure': True,
        'escalate_margin': 0.25,
        'per_subtask_routing': True,
        'gpu': 0, 'workers': 4, 'save_videos': False, 'resume': True,
    })

# B1: mimic-0 on disjoint ASM training split iid11 (n=400, workers=2, B=1 CUDA graphs + T5 cache)
save('g2_mimic0_iid11', {
    'name': 'g2_mimic0_iid11',
    'controller': 'vla',
    'suite': 'simpler',
    'layouts': 'iid11',
    'policy': {'kind': 'mimic', 'fast': True, 'mimic_execute': 5, 'mimic_action_steps': 10},
    'gpu': 0, 'workers': 2, 'save_videos': False, 'resume': True,
})

# B3: Live closed-loop Planner (rule) + mimic-0 + ASM on T1 harsh depth (n=400, rule planner avoids
# loading Qwen3-VL alongside 42 GB Cosmos-Predict2 2B on 48 GB GPU 0)
save('g2_closed_loop_mimic0_asm_t1_harsh', {
    'name': 'g2_closed_loop_mimic0_asm_t1_harsh',
    'controller': 'selector',
    'suite': 'simpler',
    'layouts': 'iid16',
    'noise': {'depth': 'harsh', 'rgb': 'none', 'missing_depth': 'none', 'seed': 0},
    'planner': {
        'task_source': 'rule',
        'target_source': 'camera',
        'planner_seed': 0,
        'planning_time': 0.75,
        'use_screw_precheck': True,
        'fast': True,
    },
    'policy': {'kind': 'mimic', 'fast': True, 'mimic_execute': 5, 'mimic_action_steps': 10},
    'selector_path': str(models / 'asm_mimic0_seen.json'),
    'gpu': 0, 'workers': 1, 'save_videos': False, 'resume': True,
})
print('Wrote configs to', cfgs_dir)
"

# ---- PHASE A: Final Robustness Tests (Monocular depth, harsh_x2, mid-episode escalation, T5 subtask) ----
for cfg in \
    ablation_t1_miss_monodepth \
    ablation_vlmplan_t1_harsh_x2 \
    ablation_escalate_t1_harsh \
    ablation_escalate_t3_harsh \
    ablation_per_subtask_t5_harsh \
    ablation_per_subtask_t5_miss; do
    run_step "$cfg" "$VPVLA_PY" -m vpvla eval --config "$CFGS_DIR/${cfg}.json"
done

# ---- PHASE B: Second Policy Family (Planner + mimic-0 + ASM on T1 noisy depth, n=400) ----
run_step g2_mimic0_iid11 \
    "$VPVLA_PY" -m vpvla eval --config "$CFGS_DIR/g2_mimic0_iid11.json"

run_step fit_asm_mimic0 \
    "$VPVLA_PY" -m vpvla selector train \
        --pair "$BASE_RUNS/vlmplan_iid11_none:$OUT_RUNS/g2_mimic0_iid11" \
        --pair "$BASE_RUNS/vlmplan_iid11_harsh:$OUT_RUNS/g2_mimic0_iid11" \
        --pair "$BASE_RUNS/miss_iid11_none:$OUT_RUNS/g2_mimic0_iid11" \
        --candidates \
            'plan_ok,plan_path_ratio' \
            'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac' \
            'plan_ok,plan_path_ratio,grasp_valid_depth_frac,place_valid_depth_frac,grasp_depth_roughness_rel,place_depth_roughness_rel' \
        --out "$MODELS_DIR/asm_mimic0_seen.json"

run_step g2_closed_loop_mimic0_asm_t1_harsh \
    "$VPVLA_PY" -m vpvla eval --config "$CFGS_DIR/g2_closed_loop_mimic0_asm_t1_harsh.json"

# ---- Final Summary Scorer ----
run_step score_final_tests \
    "$VPVLA_PY" -c "
import json
from pathlib import Path
from vpvla.analysis import Run, offline_asm_eval, offline_energy_pareto
from vpvla.controllers.selector import TwoModelASM

out_runs = Path('$OUT_RUNS')
base_runs = Path('$BASE_RUNS')
models = Path('$MODELS_DIR')

summary = {'runs': {}, 'offline_comparisons': {}}
for name in (
    'ablation_t1_miss_monodepth',
    'ablation_vlmplan_t1_harsh_x2',
    'ablation_escalate_t1_harsh',
    'ablation_escalate_t3_harsh',
    'ablation_per_subtask_t5_harsh',
    'ablation_per_subtask_t5_miss',
    'g2_mimic0_iid11',
    'g2_closed_loop_mimic0_asm_t1_harsh',
):
    p = out_runs / name
    if (p / 'episodes.jsonl').is_file():
        r = Run.load(p)
        esc = sum(1 for e in r.records if e.controller.get('escalated'))
        pln = sum(1 for e in r.records if (e.controller.get('selector') or {}).get('choice') == 'planner')
        summary['runs'][name] = {
            'episodes': len(r.records),
            'success_pct': round(100.0 * r.success_rate(), 2),
            'mean_wall_s': round(sum(e.wall_seconds for e in r.records) / max(len(r.records), 1), 2),
            'planner_chosen': pln,
            'escalated': esc,
        }

# Offline Rich ASM vs Standard ASM on T1 clean/harsh/harsh_x2/miss
asm_std = TwoModelASM.load(models / 'asm_unified_seen.json')
asm_rich = TwoModelASM.load(models / 'asm_rich_seen.json')
vlapl_t1 = Run.load(base_runs / 'vlapl_iid16')
for label, pp in [
    ('T1_clean', base_runs / 'vlmplan_iid16_none'),
    ('T1_harsh', base_runs / 'g1_vlmplan_t1_harsh'),
    ('T1_harsh_x2', out_runs / 'ablation_vlmplan_t1_harsh_x2'),
    ('T1_miss', base_runs / 'g1_vlmplan_t1_miss'),
]:
    if (pp / 'episodes.jsonl').is_file():
        pr = Run.load(pp)
        s_std = offline_asm_eval(pr, vlapl_t1, asm_std)
        s_rich = offline_asm_eval(pr, vlapl_t1, asm_rich)
        summary['offline_comparisons'][label] = {
            'vlmplan_pct': round(100.0 * s_std['planner_rate'], 2),
            'vlapl_pct': round(100.0 * s_std['policy_rate'], 2),
            'std_asm_pct': round(100.0 * s_std['asm_rate'], 2),
            'rich_asm_pct': round(100.0 * s_rich['asm_rate'], 2),
            'oracle_pct': round(100.0 * s_std['oracle_rate'], 2),
            'std_planner_share_pct': round(100.0 * s_std['planner_share'], 2),
            'rich_planner_share_pct': round(100.0 * s_rich['planner_share'], 2),
            'rich_energy_pareto': offline_energy_pareto(pr, vlapl_t1, asm_rich),
        }

# Offline Planner + mimic-0 + ASM on T1 clean/harsh/miss
if (models / 'asm_mimic0_seen.json').is_file() and (base_runs / 'g2_mimic0_t1' / 'episodes.jsonl').is_file():
    asm_m0 = TwoModelASM.load(models / 'asm_mimic0_seen.json')
    m0_t1 = Run.load(base_runs / 'g2_mimic0_t1')
    for label, pp in [
        ('mimic0_T1_clean', base_runs / 'vlmplan_iid16_none'),
        ('mimic0_T1_harsh', base_runs / 'g1_vlmplan_t1_harsh'),
        ('mimic0_T1_miss', base_runs / 'g1_vlmplan_t1_miss'),
    ]:
        if (pp / 'episodes.jsonl').is_file():
            pr = Run.load(pp)
            s = offline_asm_eval(pr, m0_t1, asm_m0)
            summary['offline_comparisons'][label] = {
                'vlmplan_pct': round(100.0 * s['planner_rate'], 2),
                'mimic0_pct': round(100.0 * s['policy_rate'], 2),
                'asm_pct': round(100.0 * s['asm_rate'], 2),
                'oracle_pct': round(100.0 * s['oracle_rate'], 2),
                'planner_share_pct': round(100.0 * s['planner_share'], 2),
            }

(out_runs / 'final_tests_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2))
"

# ---- PHASE C (added 2026-12-04): the planner alone on unseen T5 with harsh depth and with missing target depth ----
# The base that the per-subtask runs of Phase A did not have: without it their gain has only VLA-PL to compare with.
# The steps have names of their own, so a second start of this script skips every step above (their .done markers)
# and makes only these two runs (384 episodes each, the planner settings of the per-subtask runs).
for cfg in ablation_vlmplan_t5_harsh ablation_vlmplan_t5_miss; do
    run_step "$cfg" "$VPVLA_PY" -m vpvla eval --config "$REPO_DIR/experiments/paper/configs/${cfg}.json"
done

# All runs again with the paper's scorer (CPU only, so it does not wait for the GPU as run_step does).
if [[ ! -f "$STATE/score_with_t5_planner_baselines.done" ]]; then
    check_stop
    log "[START] score_with_t5_planner_baselines"
    "$VPVLA_PY" "$REPO_DIR/experiments/paper/score_paper.py" \
        --runs-dir "$BASE_RUNS" --final-runs-dir "$OUT_RUNS" --out "$OUT_RUNS/scores_final.json" \
        > "$STEP_LOGS/score_with_t5_planner_baselines.log" 2>&1
    touch "$STATE/score_with_t5_planner_baselines.done"
    log "[DONE] score_with_t5_planner_baselines -> $OUT_RUNS/scores_final.json"
fi

log "=== ALL FINAL ROBUSTNESS TESTS + SECOND POLICY ROUTING COMPLETE ==="
