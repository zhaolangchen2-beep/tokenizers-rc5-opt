#!/usr/bin/env bash
set -eu
stage=/tmp/tok-rc5-bpe-exp.1nIJs2A3
tool=/tmp/tok-rc5-arm.lILtYRr1
cd "$stage"
experiment="$stage/hardware-phase-v1"
mkdir -p "$experiment/wheels" "$experiment/overlay"
cp -a combined-bpe "$experiment/source"
python3.11 prepare_phase.py "$experiment/source"
export PATH="$tool/cross-toolchain/bin:$tool/zig-py-cross/ziglang:$PATH"
export RUSTC="$tool/cross-toolchain/bin/rustc" RUSTDOC="$tool/cross-toolchain/bin/rustdoc"
export CARGO_HOME=/tmp/tok-rc5-rust11001-6b6c57c5/cargo-home CARGO_NET_OFFLINE=true
test "$("$RUSTC" --version | cut -d' ' -f2)" = 1.100.1
cd "$experiment/source/bindings/python"
(
    export CARGO_TARGET_DIR="$tool/target"
    export ZIG_GLOBAL_CACHE_DIR="$tool/zig-cache" ZIG_LOCAL_CACHE_DIR="$tool/zig-local"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$tool/aarch64-cc"
    export CC_aarch64_unknown_linux_gnu="$tool/aarch64-cc" AR_aarch64_unknown_linux_gnu="$tool/aarch64-ar"
    export PYO3_CROSS_PYTHON_VERSION=3.11
    python3.11 -m maturin build --release --locked --offline -j 2 --target aarch64-unknown-linux-gnu --compatibility linux --interpreter /usr/bin/python3.11 --out "$experiment/wheels"
) > "$experiment/arm-build.log" 2>&1 &
arm_pid=$!
(
    export CARGO_TARGET_DIR="$tool/native-target"
    python3.11 -m maturin build --release --locked --offline -j 2 --compatibility linux --interpreter /usr/bin/python3.11 --out "$experiment/wheels"
    unzip -qo "$experiment"/wheels/*x86_64.whl -d "$experiment/overlay"
) > "$experiment/x86-build.log" 2>&1 &
amd_pid=$!
wait "$arm_pid"
wait "$amd_pid"
sha256sum "$experiment"/wheels/*.whl
