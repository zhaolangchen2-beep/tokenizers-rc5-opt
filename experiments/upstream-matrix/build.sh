#!/usr/bin/env bash
# Run with bash on Linux. A and C are independent builds of the same revision.
set -euo pipefail
: "${BASE:?Tokenizers base revision}" "${CANDIDATE:?Tokenizers candidate revision}"
: "${TOKBENCH:?path to local tokbench git repository}" "${OUT:?new build directory}"
tools=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$tools/../.." && pwd)
bench=$(cd "$TOKBENCH" && pwd)
pin=76d9f254678d52fb7bd8765b7a3af9eb4b91699e
base=$(git -C "$repo" rev-parse --verify "$BASE^{commit}")
cand=$(git -C "$repo" rev-parse --verify "$CANDIDATE^{commit}")
git -C "$repo" merge-base --is-ancestor "$base" "$cand"
test "$base" != "$cand"
git -C "$bench" cat-file -e "$pin^{commit}"
mkdir "$OUT"
root=$(cd "$OUT" && pwd)
target=${TARGET:-$(rustc -vV | sed -n 's/^host: //p')}
for arm in A B C; do
    rev=$base
    if [[ $arm == B ]]; then rev=$cand; fi
    work="$root/$arm"
    mkdir -p "$work/src" "$work/bench"
    git -C "$repo" archive "$rev" tokenizers | tar -xf - -C "$work/src"
    git -C "$bench" archive "$pin" | tar -xf - -C "$work/bench"
    (
        cd "$work/bench"
        git apply "$repo/handoff/benchmarks/upstream-contribution/tokbench-pin.patch"
        python3 - <<'PY'
from pathlib import Path
p = Path("engines/pipeline/Cargo.toml")
s = p.read_text()
old = 'git = "https://github.com/huggingface/tokenizers", rev = "5bd5a4299a1da933ea37afd3920e2d987b842ad9"'
for crate in ("tk-encode", "tk-serialize", "tk-convert"):
    source = crate + " = { " + old
    if s.count(source) != 1:
        raise ValueError("Unexpected adapter dependency " + crate)
    s = s.replace(source, crate + ' = { path = "../../../src/tokenizers/' + crate + '"')
p.write_text(s)
PY
    )
    export CARGO_TARGET_DIR="$work/target"
    flags=(--offline --release --target "$target" -j "${JOBS:-4}")
    # Re-resolve only the disposable driver's lockfile after converting Git deps to paths.
    (cd "$work/bench" && cargo build "${flags[@]}" -p tokbench --features pipeline)
    cp "$work/target/$target/release/tokbench" "$work/"
    ws="$work/src/tokenizers"
    mkdir -p "$ws/tk-serialize/examples"
    cp "$tools/long_run.rs" "$tools/../upstream-nine/"{ids,batch}.rs "$ws/tk-serialize/examples/"
    (cd "$ws" && cargo build "${flags[@]}" --locked -p tk-serialize \
        --features normalizers,unicode-scripts,bpe,unigram,wordpiece,wordlevel,parallelism \
        --example long_run --example ids --example batch)
    cp "$work/target/$target/release/examples/"{long_run,ids,batch} "$work/"
    printf '%s\n' "$rev" > "$work/revision"
done
cmp "$root/A/bench/Cargo.lock" "$root/C/bench/Cargo.lock"
