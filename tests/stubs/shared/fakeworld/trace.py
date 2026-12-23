"""What each process was asked to do, written as JSON lines for tests/test_end_to_end.py."""

import json
import os
import sys
import time
from pathlib import Path

FOLDER = Path(os.environ["E2E_TRACE"])
WAIT_SECONDS = 60
MEETINGS = 40
_started, _meetings = False, 0


def record(event, **fields):
    global _started
    with (FOLDER / f"{os.getpid()}.jsonl").open("a", encoding="utf-8") as out:
        if not _started:
            _started = True
            main = sys.modules["__main__"]
            start = {
                "module": main.__spec__.name,
                "file": main.__file__,
                "environment": os.environ["E2E_ENVIRONMENT"],
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "gpu_order": os.environ.get("CUDA_DEVICE_ORDER"),
                "mps": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
            }
            out.write(json.dumps(start) + "\n")
        out.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")


def record_load(**fields):
    import torch

    record("load", **fields, tf32=torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32)


def record_batch(texts):
    """Several requests in one model call, unless a server warms up."""
    if len(texts) > 1 and "warm up" not in texts[0]:
        record("batch", rows=len(texts))


def meet_other_workers():
    """Let every worker take its first steps at the same time as the others, so that their requests overlap."""
    global _meetings
    if _meetings == MEETINGS:
        return
    _meetings += 1
    with (FOLDER / f"{os.getpid()}.meetings").open("a") as out:
        out.write(".")
    deadline = time.monotonic() + WAIT_SECONDS
    while sum(f.stat().st_size >= _meetings for f in FOLDER.glob("*.meetings")) < int(os.environ["E2E_WORKERS"]):
        if time.monotonic() > deadline:
            raise TimeoutError(f"The other workers did not come to step {_meetings}")
        time.sleep(0.001)
