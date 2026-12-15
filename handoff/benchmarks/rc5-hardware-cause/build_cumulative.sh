#!/usr/bin/env bash
set -euo pipefail
stage=/tmp/tok-rc5-bpe-exp.1nIJs2A3
tool=/tmp/tok-rc5-arm.lILtYRr1
output=$PWD
arch=$1
shift
export PATH="$tool/cross-toolchain/bin:$tool/zig-py-cross/ziglang:$PATH"
export RUSTC="$tool/cross-toolchain/bin/rustc" RUSTDOC="$tool/cross-toolchain/bin/rustdoc"
export CARGO_HOME=/tmp/tok-rc5-rust11001-6b6c57c5/cargo-home CARGO_NET_OFFLINE=true
export PYTHONPATH="$stage"
test "$("$RUSTC" --version | cut -d' ' -f2)" = 1.100.1
flags=()
if [[ "$arch" == arm ]]; then
    export CARGO_TARGET_DIR="$tool/target"
    export ZIG_GLOBAL_CACHE_DIR="$tool/zig-cache" ZIG_LOCAL_CACHE_DIR="$tool/zig-local"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$tool/aarch64-cc"
    export CC_aarch64_unknown_linux_gnu="$tool/aarch64-cc" AR_aarch64_unknown_linux_gnu="$tool/aarch64-ar"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=${ARM_TARGET_FEATURES:-+crc}"
    export PYO3_CROSS_PYTHON_VERSION=3.11
    flags=(--target aarch64-unknown-linux-gnu)
else
    export CARGO_TARGET_DIR="$tool/native-target"
fi
for variant in "$@"; do
    dir="$output/$arch/$variant"
    mkdir -p "$dir/wheels"
    if [[ ! -d "$dir/source" ]]; then
        python3.11 prepare_cumulative.py "$stage" "$dir/source" "$variant"
    fi
    (
        cd "$dir/source/bindings/python"
        nice -n 10 python3.11 -m maturin build --release --locked --offline -j 3 \
            "${flags[@]}" --compatibility linux --interpreter /usr/bin/python3.11 --out "$dir/wheels"
    ) > "$dir/build.log" 2>&1 || { tail -60 "$dir/build.log"; exit 1; }
    mkdir -p "$dir/overlay"
    unzip -qo "$dir"/wheels/*.whl -d "$dir/overlay"
    sha256sum "$dir"/wheels/*.whl
done
