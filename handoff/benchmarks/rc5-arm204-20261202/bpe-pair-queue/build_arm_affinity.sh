#!/usr/bin/env bash
set -euo pipefail
stage=$PWD
arm=/tmp/tok-rc5-arm.lILtYRr1
rust_bin="$arm/cross-toolchain/bin"
export PATH="$rust_bin:$arm/zig-py-cross/ziglang:$PATH" RUSTC="$rust_bin/rustc" RUSTDOC="$rust_bin/rustdoc"
export CARGO_HOME=/tmp/tok-rc5-rust11001-6b6c57c5/cargo-home CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="$arm/target"
export ZIG_GLOBAL_CACHE_DIR="$arm/zig-cache" ZIG_LOCAL_CACHE_DIR="$arm/zig-local"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$arm/aarch64-cc"
export CC_aarch64_unknown_linux_gnu="$arm/aarch64-cc" AR_aarch64_unknown_linux_gnu="$arm/aarch64-ar"
export PYO3_CROSS_PYTHON_VERSION=3.11
test "$("$RUSTC" --version | cut -d' ' -f2)" = 1.100.1
variant=$1
mkdir "$variant"
mkdir -p "wheels/$variant"
tar -xf tok-rc5-bpe-1619e7af-1nIJs2A3.tar -C "$variant"
python3.11 prepare_incremental_bpe.py combined-bpe "$variant"
if [[ "$variant" != arm-tsv110 ]]; then
    python3.11 prepare_arm_affinity.py "$variant" "$variant"
fi
if [[ "$variant" == arm-tsv110 || "$variant" == arm-crc || "$variant" == arm-crc-finer ]]; then
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=tsv110"
fi
(
    cd "$variant/bindings/python"
    nice -n 10 python3.11 -m maturin build --release --locked --offline -j 4 \
        --target aarch64-unknown-linux-gnu --compatibility linux \
        --interpreter /usr/bin/python3.11 --out "$stage/wheels/$variant"
) > "$variant.log" 2>&1 || { tail -80 "$variant.log"; exit 1; }
sha256sum wheels/"$variant"/*.whl
