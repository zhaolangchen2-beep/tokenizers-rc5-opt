#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$dir" rev-parse --show-toplevel)
base=3b2715eec68ee8f1fc18ab03c460d2f6f9bb8a6a
out=$(mktemp -d "${TMPDIR:-/tmp}/rc5-48.XXXXXXXX")
echo "Build directory: $out"
git -C "$root" -c core.autocrlf=false archive "$base" LICENSE tokenizers bindings/python | tar -x -C "$out"
cd "$out"
git apply --check --whitespace=nowarn "$dir/accepted.patch"
git apply --whitespace=nowarn "$dir/accepted.patch"
if [[ ${1:-} == --source-only ]]; then exit 0; fi
export PYO3_PYTHON=$(command -v python3.11)
python3.11 -c 'import sys; assert sys.implementation.name == "cpython" and sys.version_info[:2] == (3,11)'
case $(uname -m) in
  aarch64) cpu=hip12 ;;
  x86_64) cpu=native ;;
  *) echo "Unsupported architecture" >&2; exit 1 ;;
esac
target="$(uname -m)-unknown-linux-gnu"
export CARGO_TARGET_DIR="$out/target"
(cd tokenizers && cargo test --locked -j "${JOBS:-6}" -p tk-encode --features bpe,normalizers,parallelism,fancy-regex --lib)
cd bindings/python
rustc -Vv
RUSTFLAGS="-C target-cpu=$cpu" cargo build --locked --release --target "$target" -j "${JOBS:-6}"
mkdir "$out/pkg"
cp -R python/tokenizers "$out/pkg/"
cp "$out/target/$target/release/libtokenizers.so" "$out/pkg/tokenizers/tokenizers.so"
sha256sum "$out/pkg/tokenizers/tokenizers.so"
echo "Package: $out/pkg"
