#!/usr/bin/env bash
set -euo pipefail
# Run from hardware-phase-v1 on the cross-build host.
experiment="$PWD"
tool=/tmp/tok-rc5-arm.lILtYRr1
mkdir -p fastest-wheels
test ! -e fastest-source
cp -a ../arm-crc-finer fastest-source
python3.11 ../prepare_phase.py fastest-source
export PATH="$tool/cross-toolchain/bin:$tool/zig-py-cross/ziglang:$PATH"
export RUSTC="$tool/cross-toolchain/bin/rustc" RUSTDOC="$tool/cross-toolchain/bin/rustdoc"
export CARGO_HOME=/tmp/tok-rc5-rust11001-6b6c57c5/cargo-home CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="$tool/target" ZIG_GLOBAL_CACHE_DIR="$tool/zig-cache" ZIG_LOCAL_CACHE_DIR="$tool/zig-local"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$tool/aarch64-cc"
export CC_aarch64_unknown_linux_gnu="$tool/aarch64-cc" AR_aarch64_unknown_linux_gnu="$tool/aarch64-ar"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=tsv110"
export PYO3_CROSS_PYTHON_VERSION=3.11
cd fastest-source/bindings/python
python3.11 -m maturin build --release --locked --offline -j 2 --target aarch64-unknown-linux-gnu --compatibility linux --interpreter /usr/bin/python3.11 --out "$experiment/fastest-wheels"
