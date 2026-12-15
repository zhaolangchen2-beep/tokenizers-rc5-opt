"""Trace BPE dense pairs and generate a cache-line-tiled RC5 benchmark build."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
from struct import iter_unpack


SIDE = 512
TILE_HEIGHTS = (1, 2, 4, 8, 16, 32)
LOOKUP = "            let slot = self.top_index.at((a << 9 | b) as usize);"


def replace(path, before, after):
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f"{path}: expected one occurrence of {before!r}")
    path.write_text(source.replace(before, after))


def patch_trace(root):
    tables = root / "tables.rs"
    replace(tables, LOOKUP, "            trace_dense_pair(*a, *b);\n" + LOOKUP)
    with tables.open("a") as stream:
        stream.write(r"""

thread_local! {
    static DENSE_TRACE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(never)]
fn trace_dense_pair(a: u32, b: u32) {
    DENSE_TRACE.with_borrow_mut(|pending| {
        pending.extend_from_slice(&(a << 9 | b).to_le_bytes());
    });
}

pub(super) fn dump_dense_trace() {
    use std::io::Write;
    let Some(dir) = std::env::var_os("HF_BENCH_DENSE_TRACE") else { return; };
    let thread = std::thread::current();
    let path = std::path::PathBuf::from(dir).join(format!("{:?}.trace", thread.id()));
    DENSE_TRACE.with_borrow_mut(|pending| {
        if !pending.is_empty() {
            std::fs::OpenOptions::new().create(true).append(true).open(path)
                .unwrap().write_all(pending).unwrap();
            pending.clear();
        }
    });
}
""")
    anchor = "        // SAFETY: `cursor` counts every token written, by the fast paths and the slow one alike."
    replace(root / "model.rs", anchor, "        super::tables::dump_dense_trace();\n" + anchor)


def patch_layout(root, height):
    tables = root / "tables.rs"
    replace(tables, "pub(crate) struct BpeTables {", f"""// One 64-byte cache line holds a {height} × {32 // height} tile of u16 indices.
#[inline(always)]
fn dense_offset(a: usize, b: usize) -> usize {{
    const HEIGHT: usize = {height};
    const WIDTH: usize = 32 / HEIGHT;
    ((a / HEIGHT) * (512 / WIDTH) + b / WIDTH) * 32
        + (a % HEIGHT) * WIDTH + b % WIDTH
}}

pub(crate) struct BpeTables {{""")
    replace(tables, "top_index[slot] = top_values.len() as u16;",
            "top_index[dense_offset(slot >> 9, slot & 511)] = top_values.len() as u16;")
    replace(tables, "        for (slot, &index) in self.top_index.iter().enumerate() {",
            """        for slot in 0..512 * 512 {
            let index = self.top_index[dense_offset(slot >> 9, slot & 511)];""")
    replace(tables, LOOKUP, "            let slot = self.top_index.at(dense_offset(*a as usize, *b as usize));")
    anchor = "        assert_eq!(&*tables.unmap, &[0, 1, 2, 3]);"
    replace(tables, anchor,
            anchor + "\n        assert_eq!(tables.merge_list(), vec![(0, 0, 1), (1, 3, 0)]);")
    with tables.open("a") as stream:
        stream.write("""

#[test]
fn dense_layout_keeps_all_grid_cells_distinct() {
    let mut seen = vec![false; 512 * 512];
    for a in 0..512 {
        for b in 0..512 {
            let offset = dense_offset(a, b);
            assert!(!seen[offset], "duplicate offset for ({a}, {b})");
            seen[offset] = true;
        }
    }
    assert!(seen.into_iter().all(|cell| cell));
}
""")


def line_offsets(height):
    width = 32 // height
    return [
        ((a // height) * (SIDE // width) + b // width) * 64
        + ((a % height) * width + b % width) * 2
        for a in range(SIDE) for b in range(SIDE)
    ]


def replay(traces, addresses, sets, ways, skew):
    misses = 0
    for trace in traces:
        cache = [OrderedDict() for _ in range(sets)]
        for (pair,) in iter_unpack("<I", trace):
            line = (addresses[pair] + skew) // 64
            slot = cache[line % sets]
            if line in slot:
                slot.move_to_end(line)
            else:
                misses += 1
                slot[line] = None
                if len(slot) > ways:
                    slot.popitem(last=False)
    return misses


def simulate(directory):
    traces = [path.read_bytes() for path in sorted(directory.glob("*.trace"))]
    queries = sum(len(trace) // 4 for trace in traces)
    if not queries:
        raise ValueError("No dense-pair samples")
    counts = {}
    for height in TILE_HEIGHTS:
        addresses = line_offsets(height)
        counts[height] = {
            arch: {skew: replay(traces, addresses, sets, ways, skew) for skew in (0, 16, 32, 48)}
            for arch, sets, ways in (("204", 256, 4), ("9654", 64, 8))
        }
    return {"queries": queries, "worker_traces": len(traces), "simulated_refills": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("trace", "layout", "simulate"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--height", type=int, choices=TILE_HEIGHTS, default=1)
    args = parser.parse_args()
    if args.mode == "simulate":
        print(json.dumps(simulate(args.path), indent=2))
    else:
        root = args.path / "tokenizers/tk-encode/src/models/bpe"
        if args.mode == "trace":
            patch_trace(root)
        else:
            patch_layout(root, args.height)
