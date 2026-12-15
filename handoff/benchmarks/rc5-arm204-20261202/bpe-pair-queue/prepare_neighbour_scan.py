"""Count which queue rewrites can overlap two filtered PtrHash accesses."""

import json
from pathlib import Path
import sys

from prepare_bpe_experiment import Source, splitmix_filter


def prepare(source):
    splitmix_filter(source, True)
    rep = source.replace
    pair_map = "pair_map.rs"
    rep(pair_map, "    pub fn get(&self, key: u64) -> u64 {", """    pub(super) fn target_passes_filter(&self, key: u64) -> bool {
        let hash = splitmix64(key);
        self.filter_passes(hash)
    }

    #[inline(always)]
    fn filter_passes(&self, hash: u64) -> bool {
        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        self.reject[filter_slot] & bits == bits
    }

    #[inline]
    pub fn get(&self, key: u64) -> u64 {""")
    rep(pair_map, """        let filter_slot = (hash >> 12) as usize & (self.reject.len() - 1);
        let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
        if self.reject[filter_slot] & bits != bits {""",
        "        if !self.filter_passes(hash) {")
    rep("merge_hot_cold_queue.rs",
        "        if self.left_pair_index != NONE {\n            // the pair to the left",
        """        if super::pair_queue_diag::active() {
            let class = |index, right_side| {
                if index == NONE {
                    return 0;
                }
                let entry = &entries[index as usize];
                let (a, b) = if right_side {
                    (self.merged_symbol, entry.right_symbol)
                } else {
                    (entry.left_symbol, self.merged_symbol)
                };
                if (a | b) < 512 {
                    1
                } else if tables.pair_table.target_passes_filter((u64::from(a) << 32) | u64::from(b)) {
                    3
                } else {
                    2
                }
            };
            super::pair_queue_diag::neighbour_pair(
                class(self.left_pair_index, false), class(self.right_pair_index, true),
            );
        }
        if self.left_pair_index != NONE {
            // the pair to the left""")
    diag = "pair_queue_diag.rs"
    rep(diag, "    filter_rejects: u64,", "    filter_rejects: u64,\n    neighbours: [[u64; 4]; 4],")
    rep(diag, "            filter_rejects: 0,", "            filter_rejects: 0,\n            neighbours: [[0; 4]; 4],")
    rep(diag, "pub fn report() {", """pub(super) fn active() -> bool {
    STATS.with_borrow(|state| state.as_ref().is_some_and(|stats| stats.current.is_some()))
}

pub(super) fn neighbour_pair(left: usize, right: usize) {
    STATS.with_borrow_mut(|state| {
        if let Some(stats) = state.as_mut() {
            stats.neighbours[left][right] += 1;
        }
    });
}

pub fn report() {""")
    rep(diag, '        eprintln!("BPE_DIAG_END");',
        '        eprintln!("BPE_NEIGHBOURS {:?}", stats.neighbours);\n        eprintln!("BPE_DIAG_END");')


def summary(path):
    prefix = "BPE_NEIGHBOURS "
    lines = path.read_text().splitlines()
    matrices = [json.loads(line.removeprefix(prefix)) for line in lines if line.startswith(prefix)]
    if not matrices or len(matrices) != lines.count("BPE_DIAG_END"):
        raise ValueError("Missing per-request matrix")
    matrix = matrices[-1]
    total = sum(map(sum, matrix))
    last_begin = max(index for index, line in enumerate(lines) if line.startswith("BPE_DIAG_BEGIN "))
    queue_rows = [line.split() for line in lines[last_begin:] if line.startswith("BPE_DIAG_ROW ")]
    if total != sum(int(row[-3]) - int(row[-2]) for row in queue_rows):
        raise ValueError("Matrix and effective queue pop counts disagree")
    present = sum(sum(row[1:]) for row in matrix[1:])
    cold = sum(sum(row[2:]) for row in matrix[2:])
    return {
        "requests": len(matrices),
        "axis": ["missing", "dense", "filter_reject", "PtrHash"],
        "rows_left_columns_right": matrix,
        "merges": total,
        "both_present": present,
        "both_cold": cold,
        "both_ptrhash": matrix[3][3],
        "any_ptrhash": sum(matrix[3]) + sum(row[3] for row in matrix) - matrix[3][3],
        "both_ptrhash_pct_of_merges": 100 * matrix[3][3] / total,
    }


if __name__ == "__main__":
    command, path = sys.argv[1:]
    if command == "summary":
        print(json.dumps(summary(Path(path)), indent=2))
    elif command == "diagnostics-neighbours":
        prepare(Source(Path(path)))
    else:
        raise ValueError(f"Unknown command {command}")
