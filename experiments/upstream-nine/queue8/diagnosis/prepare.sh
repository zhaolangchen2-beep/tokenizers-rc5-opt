#!/usr/bin/env bash
# Run in a new directory, with the tokenizer checkout as the first argument.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$1" && pwd)
for prefix in rc main; do
    if [[ "$prefix" == rc ]]; then
        revision=1915b16c31697df364a757bfddb6841012e8f4eb
    else
        revision=c5665e3c13f381d2cf619152d984951c3b2fa86e
    fi
    mkdir "$prefix"
    git -C "$repo" -c core.autocrlf=false archive "$revision" tokenizers ':!tokenizers/LICENSE' | tar xf - --strip-components=1 -C "$prefix"
    git -C "$repo" show "$revision:LICENSE" > "$prefix/LICENSE"
    cp -a "$prefix" "${prefix}8"
    (cd "${prefix}8" && git apply -p2 "$here/../queue8.patch")
done
python3 "$here/instrument.py"
python3 "$here/adapt.py"
for v in rc rc8 main main8 rcstat mainstat single short gate; do
    p="$v/tk-serialize/examples/probe.rs"
    cp "$here/probe.rs" "$p"
    if [[ "$v" == rc* ]]; then
        sed -i 's/set_max_threads/set_num_threads/;s/\.without_padding().without_truncation()//' "$p"
    fi
    if [[ "$v" == *stat ]]; then
        sed -i 's|// RESET|tk_encode::qprof::report();|;s|// DUMP|print!("{:?}",tk_encode::qprof::report());|' "$p"
    fi
    (cd "$v" && CARGO_TARGET_DIR="$PWD/target" cargo build --locked --release -p tk-serialize --example probe \
        --features normalizers,unicode-scripts,bpe,unigram,wordpiece,wordlevel,parallelism)
    cp "$v/target/release/examples/probe" "$v.bin"
done
