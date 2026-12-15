"""Build isolated left/right direct-row candidates on the RC5 cold table."""

from argparse import ArgumentParser
from pathlib import Path

from prepare_bpe_experiment import Source, diagnostics, filter_variant


def direct(source, use_right):
    filter_variant(source, "filter-block")
    code = Path(__file__).with_name("singleton_pairs.rs").read_text(encoding="utf-8")
    (source.bpe / "singleton_pairs.rs").write_text(
        code.replace("DIRECT_USE_RIGHT", "true" if use_right else "false"),
        encoding="utf-8", newline="\n",
    )
    rep = source.replace
    rep("mod.rs", "mod pair_map;", "mod pair_map;\nmod singleton_pairs;")
    rep("tables.rs", "use crate::models::bpe::pair_map::MphfMap;",
        "use crate::models::bpe::singleton_pairs::ColdPairs;")
    rep("tables.rs", "[`MphfMap`]", "[`ColdPairs`]")
    rep("tables.rs", "    pub pair_table: MphfMap, // MPHF! because memory efficiency + bitwise makes check not costly",
        "    pub(super) pair_table: ColdPairs,")
    rep("tables.rs", "let pair_table = MphfMap::build(keys, values);",
        "let pair_table = ColdPairs::build(keys, values);")


def count(source):
    diagnostics(source)
    rep = source.replace
    rep("tables.rs", "    pub any_unsafe: bool,", "    pub any_unsafe: bool,\n    cold_degree: Box<[[u8; 2]]>,")
    rep("tables.rs", "        let pair_table = MphfMap::build(keys, values);", """        let mut cold_degree = vec![[0u8; 2]; unmap.len()];
        for &(a, b) in &keys {
            let left = &mut cold_degree[a as usize][0];
            *left = (*left + 1).min(2);
            let right = &mut cold_degree[b as usize][1];
            *right = (*right + 1).min(2);
        }
        let mut rows = [[0u64; 3]; 2];
        let mut keys_by_degree = [[0u64; 3]; 2];
        for degrees in &cold_degree {
            for (side, &degree) in degrees.iter().enumerate() {
                rows[side][degree as usize] += 1;
            }
        }
        for &(a, b) in &keys {
            keys_by_degree[0][cold_degree[a as usize][0] as usize] += 1;
            keys_by_degree[1][cold_degree[b as usize][1] as usize] += 1;
        }
        eprintln!("BPE_DIRECT_ROWS {rows:?}");
        eprintln!("BPE_DIRECT_KEYS {keys_by_degree:?}");
        let pair_table = MphfMap::build(keys, values);""")
    rep("tables.rs", "                any_unsafe: unsafe_merges > 0,",
        "                any_unsafe: unsafe_merges > 0,\n                cold_degree: cold_degree.into_boxed_slice(),")
    rep("tables.rs", "        super::pair_queue_diag::pair(dense, key, value);", """        super::pair_queue_diag::pair(dense, key, value);
        if !dense {
            super::pair_queue_diag::degrees(
                self.cold_degree[*a as usize][0],
                self.cold_degree[*b as usize][1],
                value != u64::MAX,
            );
        }""")
    rep("pair_queue_diag.rs", "    filter_rejects: u64,", "    filter_rejects: u64,\n    degrees: [[[u64; 2]; 3]; 2],")
    rep("pair_queue_diag.rs", "            filter_rejects: 0,", "            filter_rejects: 0,\n            degrees: [[[0; 2]; 3]; 2],")
    rep("pair_queue_diag.rs", "pub fn report() {", """pub(super) fn degrees(left: u8, right: u8, hit: bool) {
    STATS.with_borrow_mut(|state| {
        if let Some(stats) = state.as_mut().filter(|stats| stats.current.is_some()) {
            stats.degrees[0][left as usize][usize::from(!hit)] += 1;
            stats.degrees[1][right as usize][usize::from(!hit)] += 1;
        }
    });
}

pub fn report() {""")
    rep("pair_queue_diag.rs", '        eprintln!("BPE_DIAG_END");',
        '        eprintln!("BPE_DIRECT_QUERIES {:?}", stats.degrees);\n        eprintln!("BPE_DIAG_END");')


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("variant", choices=("direct-left", "direct-right", "diagnostics-direct"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = Source(args.source)
    if args.variant == "diagnostics-direct":
        count(source)
    else:
        direct(source, use_right=args.variant == "direct-right")
