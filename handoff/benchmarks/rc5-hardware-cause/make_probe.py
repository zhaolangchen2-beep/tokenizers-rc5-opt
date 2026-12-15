from pathlib import Path
import sys

base = Path(sys.argv[1])
for target in ("sve2", "avx512"):
    src = (base / f"qwen_{target}.rs").read_text()
    Path(f"qwen_{target}.rs").write_text(src)
    anchor = "    let mut planes = Planes {" if target == "sve2" else "    let mut code = _mm512_setzero_si512();"
    before, after = src.split(anchor)
    tail = after[after.index("\n}"):]
    ret = ("let c = u64::from_le_bytes(continuations[..8].try_into().unwrap());\n"
           "    std::hint::black_box(&lookups[..8]);" if target == "sve2" else
           "let c = cont;\n    std::hint::black_box((ascii,block20,block30,blockff));")
    Path(f"masks_{target}.rs").write_text(before + "    " + ret
        + "\n    Some(Planes { cont: c, ..Planes::default() })" + tail)
