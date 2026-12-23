# One code history and reproducible lab runs

GitHub holds the shared source, the Mac is the normal editing checkout and the lab stores large inputs and raw results. The main lab checkout is `/data2/noah/VP-VLA`. The previous home and `VP-VLA-fast` paths point to that directory. They are aliases of one working tree. Editing any of the three changes the same files.

## Start on the Mac

```bash
git switch main
git pull --ff-only
scripts/yilab.sh status
```

The status command compares the checked-out branch, HEAD and uncommitted state with GitHub and the canonical lab checkout. It also lists the worktrees used for running jobs. A branch that is not on GitHub is an error, because the lab can only fetch published commits. Use `YILAB_HOST` and `YILAB_REPO` to override the SSH alias and checkout path. Connect the university VPN when SSH requires it.

## Run a checked evaluation in one command

From a clean, pushed branch, preview the exact lab launch on the Mac.

```bash
scripts/yilab.sh eval --dry-run --name planner_preview --controller planner \
  --task-source vlm --suite simpler --layouts iid30 --episodes 8 --workers 4
```

This checks the Mac against GitHub, fast-forwards a clean lab main when launching from main, pins the published revision and compares its recorded Python versions with the installed ones. On a feature branch the lab main checkout stays in place. Keep `--dry-run` first to preview pending episodes without waiting for the GPU. The preview can update the checkout and create the worktree. It writes no trials.

Remove `--dry-run` to run in the foreground through the same GPU guard. Paths in `--config` and other arguments refer to files on the lab, relative to the pin. The launcher resolves output paths, including symlinks, and requires each evaluation to have its own folder under the personal runs directory. Use the persistent terminal workflow below for jobs that must survive a laptop disconnect.

### Mixed episode lengths

The preview reports the total step limit for each worker. The default order keeps the original assignment for reproducing earlier runs. For new mixed-length runs, `--spread-tasks` distributes each task's pending layouts evenly. Both total count and per-task counts differ by at most one between workers. The setting is recorded in the run configuration. Keep the same assignment when comparing alternatives on the same trials.

```bash
scripts/yilab.sh eval --dry-run --name preview_mixed --controller vla \
  --suite novel --layouts iid36 --episodes 16 --workers 4 --spread-tasks
```

In this example the four worker budgets change from 3,840, 3,840, 5,760 and 7,680 to 5,280 steps each. With the archived [iid27 timings](../experiments/transfer/diagnostics/execution/calls.csv) held fixed, the largest sum of episode times across workers would fall from 9,794 to 7,867 seconds for VP-VLA. Actual elapsed time depends on service contention, early termination and the cost of creating more simulator environments. This calculation does not measure a speedup. The number of worker-task combinations rises from 8 to 32.

We also ran a separate [paired scheduling check](runtime/scheduling.csv) on both assignments with the VLM planner, four workers and eight iid36 trials per unfamiliar task. The original assignment took 183 seconds and solved 52 of 64. Spreading tasks took 159 seconds and solved 53. One outcome changed. The [elapsed readings](runtime/scheduling.json) include service setup and teardown, and exclude queue waits. This is one ordered comparison, with the original first. Different batching, startup conditions and cache state can affect the result. No VLA timing gain is inferred from this planner check.

## Sync the checkout separately

Commit edits and push them to GitHub. After a change reaches main, run

```bash
scripts/yilab.sh sync
scripts/yilab.sh status
```

Sync fetches the exact published revision and advances clean lab main by fast-forward. If it stops for uncommitted or divergent changes, preserve those changes on a branch and reconcile them through Git. A different feature branch on the lab is also a stop condition. Whole-tree copies, forced resets and two-way file mirroring can destroy evidence of drift.

## Check software versions

Run `scripts/yilab.sh env` on the Mac after synchronizing main. This reads package metadata on the lab with CUDA hidden. It compares the simulator, action policy, SAM, language model and mimic-video environments against the [December 20 inventory](yilab-stack.json). A nonzero exit indicates a changed checkout, an unavailable host or a list of version differences. Different services deliberately use different interpreters.

New evaluation and online learning manifests record the versions for the services they use. A resumed job checks those versions against its own original manifest. Older pinned runs do not acquire this information retroactively. The inventory covers selected dependencies, Python and the host architecture. It cannot establish identical driver versions, binary builds or rendering behavior.

To review a deliberate environment change, run `scripts/gpu0.sh environment` on the lab and compare its JSON with the inventory in Git. Keep older environments available for reproducing their jobs. Record a new baseline only after running the relevant validation checks. Neither command installs or upgrades anything.

Batched mimic-video inference (B > 1) needs a patch in the mimic-video checkout, which the package versions do not show. From a YiLab checkout of this repository, `python experiments/paper/patches/apply_mimic_video_fast_patch.py --mimic-root /data2/noah/mimic-video --check` reports whether it is there. `--apply` adds it and `--revert` removes it.

## Verify model inputs on disk

Run `scripts/yilab.sh inputs` on the Mac when deploying or reproducing a study. It reads the [input inventory](yilab-inputs.json) and checks the size and SHA-256 of 22 existing files under the personal lab directory. This reads about 27 GB on the server, including the SAM checkpoint, Qwen weights and tokenizer, the trained policy and its statistics, the released video model and three routing files. No model data cross the VPN. The check fails for missing files, unexpected ownership and links outside the account. It never downloads replacements.

The inventory records files as checked on December 21. Older manifests cover fewer inputs. In particular, the original video timing runs recorded their model directory without fingerprints of the individual weight files. A current checksum cannot prove what was installed in an earlier run. For new runs the manifest checks the inputs actually selected by that run, which may include a deliberate override.

## Combine the simulator and policy for new evaluations

Use `--core` immediately after `env` or `eval` to select the personal Python 3.10 environment for SimplerEnv and VP-VLA inference. This drops one interpreter from the evaluation stack. The launch still runs each service in a separate process. A standard VP-VLA rollout uses three environments including SAM and the language model. The video policy has its own fourth environment.

```bash
scripts/yilab.sh env --core
scripts/yilab.sh eval --core --dry-run --name core_preview --controller vla \
  --policy vpvla --suite simpler --layouts iid30 --episodes 1
```

The profile lives at `/data2/noah/iros27/runtime/core-310`. The launcher checks ownership and resolves its interpreter inside the account. It sets both Python variables, disables user site packages, and checks [the shared versions](yilab-core.json) together with the unchanged roles. For a pinned terminal use `scripts/gpu0.sh environment --core --check docs/yilab-stack.json`, then `scripts/gpu0.sh eval --core ...`. Choose a fresh run name. Omitting `--core` leaves all original paths intact. The combined environment is for evaluations only. It still uses the original base Python executable.

The [108-package inventory](runtime/core-packages.txt) records the independent package copies checked against installation records. It includes local packages and CUDA builds and is not a portable installation command. The combination passes `pip check` with NumPy 1.26.4, OpenCV 4.11 and MPlib 0.2.1. Keep the SAM 3.1 interpreter on Python 3.12, the Qwen service on Transformers 5.17 and the video policy on its CUDA 12.6 build. Changing the language model processor changes its input fields.

We ran the historical and combined environments on the same four standard tasks and four iid32 indices per task. The order was original then combined for VP-VLA and the reverse for the hybrid. All 16 hybrid routing choices matched. Two hybrid language outputs differed, and three final outcomes across the two pilots changed. The four layout groups and one pass per profile are too few to establish faster or equivalent performance. See the [paired trials](runtime/paired.csv) and [source fingerprints and comparison](runtime/comparison.json).

| Evaluation | Original solved | Combined solved | Mean seconds, original | Mean seconds, combined |
| --- | ---: | ---: | ---: | ---: |
| VP-VLA | 10/16 | 12/16 | 98.17 | 100.07 |
| Hybrid | 12/16 | 13/16 | 71.64 | 71.04 |

## Start a run from any pushed branch

```bash
revision=$(scripts/yilab.sh pin) || exit 1
printf 'YiLab working directory is %s\n' "$revision"
```

Pin creates or reuses a clean detached worktree at the complete commit ID. It links the same `playground` assets. The canonical checkout can move while the job is running. Use that printed path as the working directory in your lab terminal. A shell example using the standard lab location follows.

To recover a finished experiment's code after retiring its pin, use `scripts/yilab.sh pin 8f72af9` with the commit from the study's provenance. Both machines verify that the requested revision belongs to the current published branch. Use a full commit ID when an abbreviation is ambiguous. This command leaves the editing checkouts at their current revisions. It recovers source code only, so also check the matching environment, inputs and recorded run configuration.

```bash
# On the Mac, after the pin command above
ssh -t yilab "cd '$revision' && RUNS_DIR=/data2/noah/runs scripts/gpu0.sh eval \
  --name planner_iid30 --controller planner --task-source vlm \
  --suite simpler --layouts iid30 --episodes 8 --workers 4 --resume"
```

The command above runs in the foreground. For long jobs, enter a persistent terminal session on the lab host and run the same command there. Start a job in its pinned directory. Use a distinct run name for every changed scientific condition. The guard uses both lab queue locks, observes stop flags before launch, waits for a free GPU 0 and starts model processes with the off-limits GPU blocked. The lock only coordinates cooperating jobs. Energy experiments also need a separate log of GPU utilization. The guard resolves NVIDIA indices to device nodes, which can have different numbers.

The `eval`, `finetune`, `sweep`, `live` and `ark` modes accept their respective CLI arguments. The `counterfactual-collect` and `counterfactual-eval` modes run the two GPU steps of `experiments/counterfactual_jepa/run_yilab.sh`. That script and the live and memory study scripts call this guard themselves. Default lab paths expect a preconfigured environment file at `/data2/noah/vpvla-env.sh`. Run `scripts/gpu0.sh` directly from the selected worktree. Keep GPUs and credentials out of Git configuration.

## Resume and verify

- Keep the original worktree while a job or its retries are active. Use the same configuration and `--resume`. Ordinary evaluation writes a manifest, takes a directory lock and skips completed keys. Each launch writes its service and worker logs to a new `logs/attempt_NNN`, so `--resume` keeps the earlier ones. Live training restores the last complete frozen evaluation checkpoint and preserves interrupted suffixes separately.
- Runtime source and local model fingerprints protect new resumes. They cover the simulator source, the configured action checkpoint and its metadata, the local Qwen directory, the pinned default SAM detector or explicit detector files, and the main mimic-video weights and statistics when applicable. A VLM, depth or vision model that comes from the Hugging Face hub instead of a local folder has `sha256` null in the manifest, which means that its bytes are not identified. Machine-specific packages, nonlocal overrides and hardware can still differ. A single run manifest cannot establish identical numerical behavior.
- Keep raw logs, videos, demonstration archives and weights on the lab. Transfer the allowlisted metadata of a completed evaluation, study or fine-tuning run into a new, content-addressed snapshot. Run these commands on the Mac.

```bash
snapshot=$(python scripts/snapshot.py fetch runs/planner_iid30) || exit 1
python scripts/snapshot.py verify "$snapshot"
python -m vpvla summarize "$snapshot/runs/planner_iid30"
```

The snapshot tool checks files before and after collection and verifies the extracted content against a checksum manifest. It does not certify that an experiment has finished. The study scorers check the expected trial counts and pairing. Do not edit a snapshot in place. Recollect after completing a partial run and keep the snapshot identifier with the analysis.

## Retire a pin

After the final worker and scorer have exited, run `git worktree list` in the canonical lab checkout. Confirm that the target is a clean, detached revision, that the revision is still reachable on GitHub and that any ignored results live outside it. Use `git worktree remove /path/to/the/finished/pin` for that one worktree. Keep `playground`, raw runs, and backups outside Git. No running worker should depend on a moving branch.
