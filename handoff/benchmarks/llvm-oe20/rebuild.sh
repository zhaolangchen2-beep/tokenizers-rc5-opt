#!/usr/bin/env bash
# Run in a fresh directory on the x86 build host with the archived toolchain.
# Copy env.sh, link.py, relink.py, adapt.py and emit23.py here first.
set -euo pipefail
ulimit -c 0
source env.sh
test "$PWD" = "$D"
test "$(rustc --version | cut -d' ' -f2)" = 1.100.1
git clone --depth 1 -b dev_20.1.8 --single-branch https://atomgit.com/openeuler/llvm-project.git oe
test "$(git -C oe rev-parse HEAD)" = f7dc8f02f2952216d9c3b9a274ae8cbb894e8f7f
cmake -S oe/llvm -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DLLVM_TARGETS_TO_BUILD=AArch64 -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_ENABLE_ZSTD=OFF
nice -n 19 ninja -C build -j 32 llc
cp -a /tmp/tok-init-queue.qBZR9aVa/arm/initmerge/source .
cp link.py aarch64-cc
chmod +x aarch64-cc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$D/aarch64-cc"
for name in rust hip; do
 if [[ "$name" == hip ]]; then
  export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=hip12 -C target-feature=+crc"
 fi
 (cd "$SRC" && nice -n 15 cargo rustc --release --locked --offline -j 6 --target aarch64-unknown-linux-gnu -- --emit=llvm-ir,link)
 cp target/aarch*/release/libtokenizers.so "$name.so"
 cp link.json "$name.json"
 cp "$(find target/aarch*/release -name tokenizers.ll -printf '%T@ %p\n'|sort -rn|head -1|cut -d' ' -f2)" "$name.ll"
 if [[ "$name" == rust ]]; then cp 0-list list-base; fi
done
grep -m1 '^attributes #0 ' hip.ll | grep hip12
python3.11 adapt.py rust.ll generic.ll
build/bin/llc -O3 -relocation-model=pic -filetype=obj -mcpu=generic -mattr=+crc generic.ll -o g20.o
python3.11 adapt.py hip.ll tuned.ll
python3.11 emit23.py $tool/cross-toolchain/lib/libLLVM.so* generic.ll generic g23.o >g23.log 2>&1 &
a=$!
python3.11 emit23.py $tool/cross-toolchain/lib/libLLVM.so* tuned.ll hip12 h23.o >h23.log 2>&1 &
b=$!
build/bin/llc -O3 -relocation-model=pic -filetype=obj -mcpu=hip12 -mattr=+crc tuned.ll -o h20.o >h20.log 2>&1 &
c=$!
wait $a;wait $b;wait $c
cmp 0-list list-base
python3.11 relink.py g23 h23 g20 h20
sha256sum *.so;size *.so
for name in rust hip g20 g23 h20 h23; do
 mkdir "$name"
 cp -a /tmp/tok-init-queue.qBZR9aVa/arm/initmerge/overlay/tokenizers "$name/"
 cp "$name.so" "$name/tokenizers/tokenizers.abi3.so"
done
cp /tmp/tok-upstream512k-x86.OuIKp99f/bench*.py .
sha256sum */tokenizers/tokenizers.abi3.so bench*.py >manifest
tar czf exp.tgz rust hip g20 g23 h20 h23 bench*.py manifest
