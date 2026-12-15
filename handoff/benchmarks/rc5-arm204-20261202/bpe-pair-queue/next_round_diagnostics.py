"""Add call-site, role, warm-band and lazy-queue counts without timing them."""

from pathlib import Path

from prepare_next_round import LEFT, MULTIPASS, QUEUE, RIGHT


def instrument(source):
    rep = source.replace
    (source.bpe / "next_round_probe.rs").write_bytes(Path(__file__).with_name("next_round_probe.rs").read_bytes())
    rep("mod.rs", "mod pair_map;", "mod pair_map;\nmod next_round_probe;")
    rep("pair_queue_diag.rs", "pub fn start() {", "pub fn start() {\n    super::next_round_probe::start();")
    rep("pair_queue_diag.rs", "pub fn report() {", "pub fn report() {\n    super::next_round_probe::report();")
    rep("pair_queue_diag.rs", "pub(super) fn filtered() {", "pub(super) fn filtered() {\n    super::next_round_probe::filtered();")
    rep("tables.rs", "    pub any_unsafe: bool,", "    pub any_unsafe: bool,\n    role_ranks: Box<[[u32; 2]]>,")
    rep("tables.rs", "        let pair_table = MphfMap::build(keys, values);",
        "        super::next_round_probe::band_keys(&keys);\n        let pair_table = MphfMap::build(keys, values);")
    rep("tables.rs", "                any_unsafe: unsafe_merges > 0,", """                any_unsafe: unsafe_merges > 0,
                role_ranks: min_rank_left.into_iter().zip(min_rank_right).map(|(left, right)| [left, right]).collect(),""")
    rep("tables.rs", "    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {", """    pub(super) fn bound(&self, a: u32, b: u32) -> u32 {
        self.role_ranks[a as usize][0].max(self.role_ranks[b as usize][1])
    }

    pub(super) fn measured_value(&self, a: u32, b: u32, site: usize) -> u64 {
        let value = self.get_value(&a, &b);
        super::next_round_probe::lookup(site, a | b, value, self.bound(a, b));
        value
    }

    #[inline(always)]
    pub fn get_value(&self, a: &u32, b: &u32) -> u64 {""")
    rep("convert.rs", "trait SinkMode {", "trait SinkMode {\n    const SITE: usize;")
    for mode, site in (("MultipassSink", 0), ("QueueSink", 3)):
        head = f"impl SinkMode for {mode}<'_> {{"
        rep("convert.rs", head, head + f"\n    const SITE: usize = {site};")
    rep("convert.rs", "tables.get_value(&self.previous_symbol, &symbol)",
        "tables.measured_value(self.previous_symbol, symbol, M::SITE)")
    rep(MULTIPASS, "tables.get_value(&left_symbol, &right_symbol)",
        "tables.measured_value(left_symbol, right_symbol, 1)")
    rep(MULTIPASS, "tables.get_value(&symbols[self.write_cursor - 1], &symbol)",
        "tables.measured_value(symbols[self.write_cursor - 1], symbol, 2)")
    rep(QUEUE, "    queue.sort_cold();", "    super::next_round_probe::begin_queue(entries.len());\n    queue.sort_cold();")
    rep(QUEUE, "        entry.rewrite_neighbours(tables, entries, queue);",
        """        super::next_round_probe::merge(index);
        entry.rewrite_neighbours(tables, entries, queue, key);""")
    rep(QUEUE, "fn rewrite_neighbours(self, tables: &BpeTables, entries: &mut [Entry], queue: &mut MergeQueue)",
        "fn rewrite_neighbours(self, tables: &BpeTables, entries: &mut [Entry], queue: &mut MergeQueue, current_key: u64)")
    for site, side, left, right, expression in (
        (4, "left", "left_pair.left_symbol", "self.merged_symbol", LEFT),
        (5, "right", "self.merged_symbol", "right_pair.right_symbol", RIGHT),
    ):
        index = f"self.{side}_pair_index"
        rep(QUEUE, expression + ";", f"""tables.measured_value({left}, {right}, {site});
            super::next_round_probe::rewrite({index}, current_key, {left} | {right}, tables.bound({left}, {right}), merge);""")
