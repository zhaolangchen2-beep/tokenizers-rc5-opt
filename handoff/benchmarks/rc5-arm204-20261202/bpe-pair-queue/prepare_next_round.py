"""Generate isolated RC5 candidates for the five cold-pair hypotheses."""

from argparse import ArgumentParser
from pathlib import Path

from prepare_bpe_experiment import Source, diagnostics, filter_variant


QUEUE = "merge_hot_cold_queue.rs"
MULTIPASS = "merge_multipass.rs"
LEFT = "tables.get_value(&left_pair.left_symbol, &self.merged_symbol)"
RIGHT = "tables.get_value(&self.merged_symbol, &right_pair.right_symbol)"


def carry(source):
    rep = source.replace
    rep(QUEUE, "pub struct QueueScratch {", "pub struct QueueScratch {\n    pub(crate) pair_values: Vec<u64>,")
    for file in (QUEUE, "convert.rs"):
        rep(file, "QueueScratch { entries, queue }", "QueueScratch { entries, queue, .. }")
    rep("convert.rs", "    lowest_merge: u64,", "    lowest_merge: u64,\n    pair_values: &'a mut Vec<u64>,")
    rep("convert.rs", "        self.lowest_merge = self.lowest_merge.min(merge);",
        "        self.pair_values.push(merge);\n        self.lowest_merge = self.lowest_merge.min(merge);")
    rep("convert.rs", "symbols: &mut Vec<u32>) -> u64 {",
        "symbols: &mut Vec<u32>, pair_values: &mut Vec<u64>) -> u64 {\n        pair_values.clear();")
    rep("convert.rs", "            mode: MultipassSink {", "            mode: MultipassSink {\n                pair_values,")
    rep("model.rs", "let first_merge = self.convert_multipass(sequence, symbols);",
        "let values = &mut queue_scratch.pair_values;\n            let first_merge = self.convert_multipass(sequence, symbols, values);")
    rep("model.rs", "merge_multipass(&self.tables, symbols, first_merge);",
        "merge_multipass(&self.tables, symbols, values, first_merge);")
    rep(MULTIPASS, "symbols: &mut Vec<u32>, mut target_merge", "symbols: &mut Vec<u32>, values: &mut [u64], mut target_merge")
    rep(MULTIPASS, "            symbols,\n            len,", "            symbols,\n            values,\n            len,")
    rep(MULTIPASS, "    symbols: &mut [u32],\n    len:", "    symbols: &mut [u32],\n    values: &mut [u64],\n    len:")
    rep(MULTIPASS, "        symbols: &mut [u32],\n        cached_pair_value", "        symbols: &mut [u32],\n        values: &mut [u64],\n        cached_pair_value")
    rep(MULTIPASS, "        symbols: &mut [u32],\n        symbol: u32,", "        symbols: &mut [u32],\n        values: &mut [u64],\n        symbol: u32,")
    rep(MULTIPASS, """        let (left_symbol, right_symbol) =
            (symbols[self.read_cursor], symbols[self.read_cursor + 1]);
        let pair_value = tables.get_value(&left_symbol, &right_symbol);""",
        """        let left_symbol = symbols[self.read_cursor];
        let pair_value = values[self.read_cursor];
        debug_assert_eq!(pair_value, tables.get_value(&left_symbol, &symbols[self.read_cursor + 1]));""")
    rep(MULTIPASS, "self.write(tables, symbols, merged_symbol, None)", "self.write(tables, symbols, values, merged_symbol, None)")
    rep(MULTIPASS, "self.write(tables, symbols, left_symbol, cached_pair_value)", "self.write(tables, symbols, values, left_symbol, cached_pair_value)")
    rep(MULTIPASS, "            self.next_merge = cmp::min(self.next_merge, rank);",
        "            values[self.write_cursor - 1] = rank;\n            self.next_merge = cmp::min(self.next_merge, rank);")
    rep(MULTIPASS, "state.step(tables, symbols, cached_pair_value)", "state.step(tables, symbols, values, cached_pair_value)")
    rep(MULTIPASS, "state.write(tables, symbols, last_symbol, cached_pair_value)", "state.write(tables, symbols, values, last_symbol, cached_pair_value)")


def roles(source, reuse_initial=False):
    rep = source.replace
    rep("tables.rs", "    pub any_unsafe: bool,", "    pub any_unsafe: bool,\n    roles: Box<[u8]>,")
    rep("tables.rs", "                any_unsafe: unsafe_merges > 0,", """                any_unsafe: unsafe_merges > 0,
                roles: min_rank_left.iter().zip(&min_rank_right).map(|(&left, &right)| {
                    u8::from(left != u32::MAX) | (u8::from(right != u32::MAX) << 1)
                }).collect(),""")
    rep("tables.rs", "    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {", """    pub(super) fn role_symbol(&self, id: u32) -> u32 {
        id | ((self.roles.get(id as usize).copied().unwrap_or(0) as u32) << 30)
    }

    #[inline(always)]
    pub(super) fn lookup_roles(&self, left: u32, right: u32) -> u64 {
        let a = left & ID_MASK as u32;
        let b = right & ID_MASK as u32;
        if (a | b) >= 512 && (left & (1 << 30) == 0 || right & (1 << 31) == 0) {
            debug_assert_eq!(self.get_value(&a, &b), u64::MAX);
            return u64::MAX;
        }
        self.get_value(&a, &b)
    }

    #[inline(always)]
    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {""")
    rep("convert.rs", "struct QueueSink<'a> {", "struct QueueSink<'a> {\n    tables: &'a BpeTables,")
    for field, value in (("left_symbol", "previous"), ("right_symbol", "symbol"), ("merged_symbol", "(merge & ID_MASK) as u32")):
        rep("convert.rs", f"            {field}: {value},",
            f"            {field}: self.tables.role_symbol({value}),")
    rep("convert.rs", "mode: QueueSink { entries, queue }", "mode: QueueSink { entries, queue, tables: &self.tables }")
    rep(QUEUE, LEFT, "tables.lookup_roles(left_pair.left_symbol, self.merged_symbol)")
    rep(QUEUE, RIGHT, "tables.lookup_roles(self.merged_symbol, right_pair.right_symbol)")
    for side in ("left", "right"):
        rep(QUEUE, f"{side}_pair.merged_symbol = (merge & ID_MASK) as u32;",
            f"{side}_pair.merged_symbol = tables.role_symbol((merge & ID_MASK) as u32);")
    for expr in ("collapsed_symbol", "entries[index].left_symbol", "entries[index].right_symbol"):
        rep(QUEUE, f"symbols.push({expr});", f"symbols.push({expr} & ID_MASK as u32);")
    if reuse_initial:
        rep("convert.rs", "trait SinkMode {", """trait SinkMode {
    #[inline(always)]
    fn lookup_pair(&mut self, tables: &BpeTables, previous: u32, symbol: u32) -> u64 {
        tables.get_value(&previous, &symbol)
    }
""")
        rep("convert.rs", "    tables: &'a BpeTables,", """    tables: &'a BpeTables,
    left_with_roles: u32,
    right_with_roles: Option<u32>,""")
        rep("convert.rs", "impl SinkMode for QueueSink<'_> {", """impl SinkMode for QueueSink<'_> {
    #[inline(always)]
    fn lookup_pair(&mut self, tables: &BpeTables, previous: u32, symbol: u32) -> u64 {
        let left = self.right_with_roles.unwrap_or_else(|| tables.role_symbol(previous));
        let right = tables.role_symbol(symbol);
        self.left_with_roles = left;
        self.right_with_roles = Some(right);
        tables.lookup_roles(left, right)
    }
""")
        rep("convert.rs", "tables.get_value(&self.previous_symbol, &symbol)",
            "self.mode.lookup_pair(tables, self.previous_symbol, symbol)")
        rep("convert.rs", "fn record_pair(&mut self, merge: u64, previous: u32, symbol: u32) {",
            "fn record_pair(&mut self, merge: u64, _previous: u32, _symbol: u32) {")
        rep("convert.rs", "self.tables.role_symbol(previous)", "self.left_with_roles")
        rep("convert.rs", "self.tables.role_symbol(symbol)", "self.right_with_roles.expect(\"looked up before recording\")")
        rep("convert.rs", "mode: QueueSink { entries, queue, tables: &self.tables },",
            "mode: QueueSink { entries, queue, tables: &self.tables, left_with_roles: 0, right_with_roles: None },")


def warm(source, limit=4096):
    rep = source.replace
    rep("tables.rs", "    pub any_unsafe: bool,", "    pub any_unsafe: bool,\n    warm_pairs: MphfMap,")
    rep("tables.rs", "        let pair_table = MphfMap::build(keys, values);", f"""        let (warm, cold): (Vec<_>, Vec<_>) =
            keys.into_iter().zip(values).partition(|&((left, right), _)| (left | right) < {limit});
        let (warm_keys, warm_values) = warm.into_iter().unzip();
        let (cold_keys, cold_values) = cold.into_iter().unzip();
        let warm_pairs = MphfMap::build(warm_keys, warm_values);
        let pair_table = MphfMap::build(cold_keys, cold_values);""")
    rep("tables.rs", "                pair_table,", "                pair_table,\n                warm_pairs,")
    rep("tables.rs", "self.top_values.len() + self.pair_table.iter().count()",
        "self.top_values.len() + self.pair_table.iter().count() + self.warm_pairs.iter().count()")
    rep("tables.rs", "in self.pair_table.iter() {", "in self.pair_table.iter().chain(self.warm_pairs.iter()) {")
    rep("tables.rs", "        } else {\n            self.pair_table.get", f"""        }} else if (a | b) < {limit} {{
            self.warm_pairs.get(((*a as u64) << 32) | *b as u64)
        }} else {{
            self.pair_table.get""")


def lazy(source):
    rep = source.replace
    rep("tables.rs", "    pub any_unsafe: bool,", "    pub any_unsafe: bool,\n    role_ranks: Box<[[u32; 2]]>,")
    rep("tables.rs", "                any_unsafe: unsafe_merges > 0,", """                any_unsafe: unsafe_merges > 0,
                role_ranks: min_rank_left.into_iter().zip(min_rank_right).map(|(left, right)| [left, right]).collect(),""")
    rep("tables.rs", "    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {", """    pub(super) fn rank_bound(&self, left: u32, right: u32) -> u32 {
        self.role_ranks[left as usize][0].max(self.role_ranks[right as usize][1])
    }

    #[inline(always)]
    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {""")
    rep(QUEUE, "const NO_MERGE: u64 = u64::MAX;", "const NO_MERGE: u64 = u64::MAX;\nconst PENDING: u32 = u32::MAX;")
    rep(QUEUE, "        let entry = entries[index];", "        let mut entry = entries[index];")
    rep(QUEUE, "        entries[index].rank = DEAD_RANK;", """        if entry.merged_symbol == PENDING {
            let value = tables.get_value(&entry.left_symbol, &entry.right_symbol);
            let rank = (value >> 32) as u32;
            debug_assert!(rank >= entry.rank);
            entries[index].rank = rank;
            entry.merged_symbol = (value & ID_MASK) as u32;
            entries[index].merged_symbol = entry.merged_symbol;
            if rank == DEAD_RANK {
                continue;
            }
            if rank != entry.rank {
                queue.push((value & RANK_MASK) | index as u64);
                continue;
            }
        }
        entries[index].rank = DEAD_RANK;""")
    rep(QUEUE, "if entry.rank as u64 != key >> 32 {", "if entry.rank == DEAD_RANK || entry.rank as u64 != key >> 32 {")
    for side, left, right, expression in (
        ("left", "left_pair.left_symbol", "self.merged_symbol", LEFT),
        ("right", "self.merged_symbol", "right_pair.right_symbol", RIGHT),
    ):
        rep(QUEUE, f"            let merge = {expression};\n", "")
        rep(QUEUE, f"""            {side}_pair.rank = (merge >> 32) as u32;
            {side}_pair.merged_symbol = (merge & ID_MASK) as u32;
""", "")
        index = f"self.{side}_pair_index"
        rep(QUEUE, f"""            if merge != NO_MERGE {{
                queue.push((merge & RANK_MASK) | {index} as u64)
            }}""", f"""            {side}_pair.schedule(tables, queue, {index}, {left}, {right});""")
    rep(QUEUE, "impl Entry {", """impl Entry {
    #[inline(always)]
    fn schedule(&mut self, tables: &BpeTables, queue: &mut MergeQueue, index: u32, left: u32, right: u32) {
        if (left | right) < 512 {
            let merge = tables.get_value(&left, &right);
            self.rank = (merge >> 32) as u32;
            self.merged_symbol = (merge & ID_MASK) as u32;
        } else {
            self.rank = tables.rank_bound(left, right);
            self.merged_symbol = PENDING;
        }
        if self.rank != DEAD_RANK {
            queue.push((self.rank as u64) << 32 | index as u64);
        }
    }
""")
    rep(QUEUE, "/// What [`BpeTables::get_value`] returns for a pair that does not merge.\nconst NO_MERGE: u64 = u64::MAX;\n", "")


def quotient(source):
    rep = source.replace
    path = source.bpe / "quotient.rs"
    path.write_bytes(Path(__file__).with_name("quotient.rs").read_bytes())
    rep("mod.rs", "mod pair_map;", "mod pair_map;\nmod quotient;")
    rep("tables.rs", "    pub pair_table: MphfMap,", "    pub(super) pair_table: super::quotient::ColdPairs,")
    rep("tables.rs", "use crate::models::bpe::pair_map::MphfMap;\n", "")
    rep("tables.rs", "let pair_table = MphfMap::build(keys, values);",
        "let pair_table = super::quotient::ColdPairs::build(keys, values);")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("variant", choices=("carry", "roles", "roles-filter", "warm", "warm-filter",
                                            "warm8192", "warm8192-filter", "lazy", "quotient", "diagnostics-next"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = Source(args.source)
    if args.variant in ("warm", "warm-filter", "warm8192", "warm8192-filter"):
        warm(source, limit=8192 if args.variant.startswith("warm8192") else 4096)
        if args.variant.endswith("-filter"):
            filter_variant(source, "filter-block")
    elif args.variant == "roles-filter":
        roles(source, reuse_initial=True)
        filter_variant(source, "filter-block")
    elif args.variant == "diagnostics-next":
        from next_round_diagnostics import instrument
        diagnostics(source)
        filter_variant(source, "diagnostics-block")
        instrument(source)
    else:
        {"carry": carry, "roles": roles, "lazy": lazy, "quotient": quotient}[args.variant](source)
