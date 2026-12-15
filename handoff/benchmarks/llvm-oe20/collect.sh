set -euo pipefail
ulimit -c 0
echo '267e9aff7e3aac8fc69d999aeaf124e9549081aba072c07c42af2898714a6080  exp.tgz'|sha256sum -c -
tar xzf exp.tgz
sha256sum -c manifest
start=$(date +%s)
trap 'docker events --since "$start" --until "$(date +%s)" --filter type=container --filter event=die --filter event=restart --filter event=oom > events.log; wc -l events.log' EXIT
taskset -c 274 python3.11 -B run204.py results.jsonl 12 rust hip g23 g20 h23 h20 2>&1|tee run.log
# Independent confirmation, after reviewing the first run.
undefined
