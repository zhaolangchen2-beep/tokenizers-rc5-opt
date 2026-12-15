#!/usr/bin/env bash
set -euo pipefail
cd /tmp/tok-rc5-bpe-exp.1nIJs2A3
stage=$PWD
arm=/tmp/tok-rc5-arm.lILtYRr1
rust_bin="$arm/cross-toolchain/bin"
export PATH="$rust_bin:$arm/zig-py-cross/ziglang:$PATH" RUSTC="$rust_bin/rustc" RUSTDOC="$rust_bin/rustdoc"
export CARGO_HOME=/tmp/tok-rc5-rust11001-6b6c57c5/cargo-home CARGO_TARGET_DIR="$arm/target" CARGO_NET_OFFLINE=true
export ZIG_GLOBAL_CACHE_DIR="$arm/zig-cache" ZIG_LOCAL_CACHE_DIR="$arm/zig-local"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$arm/aarch64-cc"
export CC_aarch64_unknown_linux_gnu="$arm/aarch64-cc" AR_aarch64_unknown_linux_gnu="$arm/aarch64-ar"
export PYO3_CROSS_PYTHON_VERSION=3.11
test "$("$RUSTC" --version | cut -d' ' -f2)" = 1.100.1
for variant in "$@"; do
    mkdir -p "$variant" "wheels/$variant"
    tar -xf tok-rc5-bpe-1619e7af-1nIJs2A3.tar -C "$variant"
    python3.11 prepare_bpe_experiment.py "$variant" "$variant"
    (
        cd "$variant/bindings/python"
        nice -n 10 python3.11 -m maturin build --release --locked --offline -j 4 \
            --target aarch64-unknown-linux-gnu --compatibility linux \
            --interpreter /usr/bin/python3.11 --out "$stage/wheels/$variant"
    ) > "$variant.log" 2>&1 || { tail -80 "$variant.log"; exit 1; }
    sha256sum wheels/"$variant"/*.whl
done
