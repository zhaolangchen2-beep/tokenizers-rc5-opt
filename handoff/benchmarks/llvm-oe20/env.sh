set -eu
export D=/tmp/tok-oe20.BZXmguEb
tool=/tmp/tok-rc5-arm.lILtYRr1
export PATH="$tool/cross-toolchain/bin:$tool/zig-py-cross/ziglang:$PATH"
export RUSTC="$tool/cross-toolchain/bin/rustc" RUSTDOC="$tool/cross-toolchain/bin/rustdoc"
export CARGO_HOME=/tmp/tok-rc5-rust11001-6b6c57c5/cargo-home CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="$D/target"
export ZIG_GLOBAL_CACHE_DIR="$D/zig-cache" ZIG_LOCAL_CACHE_DIR="$D/zig-local"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$D/link.py"
export CC_aarch64_unknown_linux_gnu="$tool/aarch64-cc" AR_aarch64_unknown_linux_gnu="$tool/aarch64-ar"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+crc"
export PYO3_CROSS_PYTHON_VERSION=3.11
export SRC="$D/source/bindings/python"
