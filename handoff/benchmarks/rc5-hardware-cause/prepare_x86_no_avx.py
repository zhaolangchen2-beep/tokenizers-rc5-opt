"""Disable AVX-class paths in copies of the locked x86 benchmark dependencies."""
from pathlib import Path
import re
import shutil
import sys
import tomllib


tree = Path(sys.argv[1]).resolve()
registry = Path(sys.argv[2])
bindings = tree / "bindings/python"
versions = {p["name"]: p["version"] for p in tomllib.loads((bindings / "Cargo.lock").read_text())["package"]}
deps = ("memchr", "aho-corasick", "ppv-lite86", "chacha20")
detector = re.compile(r'(?:std::)?is_x86_feature_detected!\("avx(?:2|512\w*)?"\)')
chacha = re.compile(r'\bavx(?:2|512)_token\.get\(\)')
patch = ["\n[patch.crates-io]"]
for name in deps:
    versioned = f"{name}-{versions[name]}"
    vendor = tree / "no-avx-dependencies" / versioned
    shutil.copytree(registry / versioned, vendor)
    total = 0
    for path in (vendor / "src").rglob("*.rs"):
        old = path.read_text()
        new, count = (chacha if name == "chacha20" else detector).subn("false", old)
        if count:
            path.write_text(new)
            total += count
    if not total:
        raise ValueError(f"No AVX dispatch in {versioned}")
    print(f"{versioned}: disabled {total} checks")
    patch.append(f'{name} = {{ path = "../../no-avx-dependencies/{versioned}" }}')

nfc = tree / "tokenizers/tk-encode/src/normalizers/nfc_avx512.rs"
nfc.write_text('''pub(super) const FLAG: &str = "HF_NFC_AVX512";
pub(super) const TRACE_LABEL: &str = "NFC_AVX512";

pub(super) fn supported() -> bool { false }

pub(super) unsafe fn safe_prefix(_: &[u8]) -> usize { 0 }
''')
manifest = bindings / "Cargo.toml"
text = manifest.read_text()
if "[patch.crates-io]" in text:
    raise ValueError("Expected the original benchmark manifest")
manifest.write_text(text + "\n".join(patch) + "\n")
