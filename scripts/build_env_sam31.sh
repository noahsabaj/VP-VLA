#!/bin/bash
# Build the sam31 conda env for the SAM 3.1 server, `python -m vpvla.services.sam31`.
#
#   CONDA_ENVS_ROOT=/path/to/envs bash scripts/build_env_sam31.sh
#
# SAM 3.1 loads through Meta's `sam3` package, which requires Python >= 3.12,
# torch >= 2.7, numpy < 2, and setuptools < 81. The Qwen3-VL server runs in its
# own env (VLM_PYTHON with transformers 5.x + numpy 2).
set -u

CONDA=${CONDA:-conda}
ENV_PREFIX=${SAM31_ENV_PREFIX:-${CONDA_ENVS_ROOT:-${HOME}/miniconda3/envs}/sam31}
SAM3_REPO=https://github.com/facebookresearch/sam3.git
SAM3_COMMIT=2345a4ad109ac29c569da749c91d84f10dc08c40
SAM3_SRC=${SAM3_SRC:-${ENV_PREFIX}/src/sam3}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

stage() { echo ""; echo "############ $* ############"; }
fail() { echo "!!! FAILED: $*"; exit 1; }

stage "1/5 create env (python 3.12) at ${ENV_PREFIX}"
if [ -d "${ENV_PREFIX}" ]; then echo "exists, reusing"; else
  ${CONDA} create -p "${ENV_PREFIX}" python=3.12 -y || fail "conda create"
fi
PY="${ENV_PREFIX}/bin/python"
${PY} -m pip install -q --upgrade pip wheel "setuptools<81" || fail "pip bootstrap"

stage "2/5 torch 2.10.0 (CUDA 12.8)"
${PY} -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128 || fail torch

stage "3/5 Meta sam3 @ ${SAM3_COMMIT:0:7} + server deps"
if [ ! -d "${SAM3_SRC}/.git" ]; then git clone "${SAM3_REPO}" "${SAM3_SRC}" || fail "git clone"; fi
git -C "${SAM3_SRC}" fetch -q origin || fail "git fetch"
git -C "${SAM3_SRC}" checkout -q "${SAM3_COMMIT}" || fail "checkout"
${PY} -m pip install -e "${SAM3_SRC}" || fail "sam3"
${PY} -m pip install -q einops pycocotools psutil "websockets>=15" msgpack pillow \
  "numpy>=1.26,<2" "opencv-python-headless<4.12" || fail "server deps"

stage "4/5 download and check the pinned checkpoint (HF_HOME=${HF_HOME:-~/.cache/huggingface})"
CHECKPOINT=$(PYTHONPATH="${REPO}" ${PY} - <<'PYEOF'
from huggingface_hub import hf_hub_download
from pathlib import Path
from vpvla.machine import Machine
from vpvla.resolve import SAM_FILE, SAM_MODEL, SAM_REVISION, SAM_SHA256
from vpvla.store import file_digest

path = hf_hub_download(SAM_MODEL, SAM_FILE, revision=SAM_REVISION, cache_dir=Machine.load().hf_home / "hub")
if file_digest(Path(path)) != SAM_SHA256:
    raise SystemExit(f"{path} is not the pinned checkpoint")
print(path)
PYEOF
) || fail "download (license accepted and logged in?)"
echo "${CHECKPOINT}"

stage "5/5 smoke test: load SAM 3.1 via vpvla.services.sam31"
export PYTHONPATH="${REPO}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [ -n "${OFF_LIMITS_GPUS:-}" ]; then guard="${PY} -m vpvla.gpu_guard ${OFF_LIMITS_GPUS}"; fi
# shellcheck disable=SC2086 # the guard is a command of several words, or nothing
${guard:-} ${PY} - "${CHECKPOINT}" <<'PYEOF' || fail "smoke test"
import sys, time, numpy as np, torch
from vpvla.services.sam31 import SAM31Model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SAM31Model(sys.argv[1], device=device)
a = np.full((360, 360, 3), 128, np.uint8)
a[120:240, 120:240] = [220, 30, 30]
model.segment(a, "a red square")
t0 = time.time()
res = model.segment(a, "a red square")
dt = time.time() - t0
print(f"  detections: {res['num_masks']} ({dt * 1000:.0f} ms on {device})")
if not res["num_masks"]:
    raise SystemExit("  SAM 3.1 SMOKE TEST: no detection")
print("  SAM 3.1 SMOKE TEST: PASS")
PYEOF
