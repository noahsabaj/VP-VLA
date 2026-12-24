#!/usr/bin/env bash
# Run from the Mac. GitHub is the source for both fast-forwards and pinned GPU jobs.
set -euo pipefail
mode=${1:-status}
if (( $# )); then shift; fi
case "$mode" in
    status|sync|inputs) if (( $# )); then echo "Unexpected arguments for $mode." >&2; exit 2; fi ;;
    pin) if [[ $# -gt 1 || ( $# -eq 1 && ! $1 =~ ^[a-f0-9]{7,40}$ ) ]]; then echo 'Expected pin [COMMIT].' >&2; exit 2; fi ;;
    env) if [[ $# -gt 1 || ( $# -eq 1 && $1 != --core ) ]]; then echo 'Expected env [--core].' >&2; exit 2; fi ;;
    eval) if [[ $# -eq 0 || ( $# -eq 1 && $1 == --core ) ]]; then echo 'Pass a run file after eval.' >&2; exit 2; fi ;;
    *) echo 'Usage: scripts/yilab.sh [status|sync|inputs|pin [COMMIT]|env [--core]|eval [--core] RUN.json [OPTIONS...]]' >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
host="${YILAB_HOST:-yilab}"
repo="${YILAB_REPO:-/data2/noah/VP-VLA}"
branch=$(git branch --show-current)
[[ -n "$branch" ]] || { echo 'Check out a branch to compare with origin.' >&2; exit 1; }
if [[ "$mode" == sync && "$branch" != main ]]; then
    echo 'Sync only advances main. Use pin to run a pushed feature branch.' >&2
    exit 1
fi
head=$(git rev-parse HEAD)
dirty=$(git status --porcelain)
printf 'Mac    %s %s\n' "$head" "$branch" >&2
if [[ -n "$dirty" ]]; then printf '%s\n' "$dirty" >&2; fi
if ! upstream=$(git ls-remote --exit-code origin "refs/heads/$branch" | cut -f1); then
    echo "Branch $branch is not on origin, or origin is unreachable." >&2
    exit 1
fi
printf 'origin %s %s\n' "$upstream" "$branch" >&2
if [[ "$mode" != status && ( -n "$dirty" || "$head" != "$upstream" ) ]]; then
    echo 'Mac must be clean and match the pushed branch.' >&2
    exit 1
fi
if [[ "$mode" == pin && $# -eq 1 ]]; then
    revision=$(git rev-parse --verify "$1^{commit}")
    if [[ "$revision" != "$1"* ]] || ! git merge-base --is-ancestor "$revision" "$head"; then
        echo "The requested commit must be in the published history of $branch." >&2
        exit 1
    fi
    set -- "$revision"
fi
# Quote all remote parameters before the login shell parses them.
printf -v remote 'bash -s -- %q %q %q %q' "$mode" "$repo" "$branch" "$head"
if (( $# )); then
    printf -v args ' %q' "$@"
    remote+="$args"
fi
ssh -o BatchMode=yes -o ConnectTimeout=15 -- "$host" "$remote" <<'REMOTE'
set -euo pipefail
mode=$1 repo=$2 branch=$3 head=$4
shift 4
cd "$repo"
repo=$(pwd -P)
[[ -O . && -O .git ]] || { echo 'Expected a checkout owned by the login account.' >&2; exit 1; }
printf 'YiLab  %s %s (%s)\n' "$(git rev-parse HEAD)" "$(git branch --show-current)" "$repo" >&2
git status --short >&2
if [[ "$mode" == status || "$mode" == env || "$mode" == inputs ]]; then
    if [[ "$mode" == status ]]; then git worktree list >&2; fi
    [[ "$(git branch --show-current)" == "$branch" && "$(git rev-parse HEAD)" == "$head" &&
       -z "$(git status --porcelain)" ]] || { echo 'YiLab and Mac checkouts differ.' >&2; exit 1; }
    if [[ "$mode" == env ]]; then exec scripts/gpu0.sh environment "$@" --check docs/yilab-stack.json; fi
    if [[ "$mode" == inputs ]]; then
        exec nice -n 18 scripts/gpu0.sh environment --verify-inputs "$(dirname "$repo")" docs/yilab-inputs.json
    fi
    exit 0
fi
git fetch --no-tags origin "refs/heads/$branch"
[[ "$(git rev-parse FETCH_HEAD)" == "$head" ]] || { echo 'Remote origin changed. Retry.' >&2; exit 1; }
if [[ "$mode" == pin && $# -eq 1 ]]; then
    git merge-base --is-ancestor "$1" "$head" || { echo 'Revision missing from published history.' >&2; exit 1; }
    head=$1
fi
if [[ "$mode" == sync || ( "$mode" == eval && "$branch" == main ) ]]; then
    [[ "$(git branch --show-current)" == main && -z "$(git status --porcelain)" ]] || {
        echo 'YiLab main is dirty or another branch is checked out. Preserve it before syncing.' >&2; exit 1;
    }
    git merge-base --is-ancestor HEAD "$head" || { echo 'YiLab has divergent commits.' >&2; exit 1; }
    git merge --ff-only "$head" >&2
fi
if [[ "$mode" == sync ]]; then
    target=$repo
else
    pins="$(dirname "$repo")/vpvla-revisions"
    [[ -O "$(dirname "$repo")" && ! -L "$pins" && ( ! -e "$pins" || -O "$pins" ) ]] || {
        echo 'Expected an owned, local worktree parent.' >&2; exit 1;
    }
    target="$pins/$head"
    [[ ! -L "$target" ]] || { echo 'Expected a registered worktree directory.' >&2; exit 1; }
    if [[ ! -e "$target" ]]; then
        git worktree add --detach "$target" "$head" >&2
    fi
    cd "$target"
    [[ "$(git rev-parse --show-toplevel)" == "$(pwd -P)" && -z "$(git branch --show-current)" &&
       "$(git rev-parse HEAD)" == "$head" ]] || { echo 'Expected the requested detached revision.' >&2; exit 1; }
    [[ "$(realpath "$(git rev-parse --git-common-dir)")" == "$(realpath "$repo/.git")" ]] || exit 1
    if [[ -d "$repo/playground" && ! -e playground && ! -L playground ]]; then
        ln -s "$(realpath "$repo/playground")" playground
    fi
    if [[ -d "$repo/playground" && ! playground -ef "$repo/playground" ]]; then
        echo 'Pinned worktree points to different model assets.' >&2; exit 1
    fi
fi
[[ "$(git rev-parse HEAD)" == "$head" && -z "$(git status --porcelain)" ]] || {
    echo 'Revision mismatch or uncommitted edits on YiLab.' >&2; exit 1;
}
if [[ "$mode" == eval ]]; then
    printf 'Running from %s\n' "$target" >&2
    if [[ "${1:-}" == --core ]]; then
        scripts/gpu0.sh environment --core --check docs/yilab-stack.json >&2
    else
        scripts/gpu0.sh environment --check docs/yilab-stack.json >&2
    fi
    exec scripts/gpu0.sh eval "$@" </dev/null
fi
printf '%s\n' "$target"
REMOTE
if [[ "$mode" == status && ( -n "$dirty" || "$head" != "$upstream" ) ]]; then exit 1; fi
