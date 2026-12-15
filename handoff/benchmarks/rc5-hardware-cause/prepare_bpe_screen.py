"""Generate independent cache and initial-pair experiments for RC5."""
import argparse
from pathlib import Path


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one occurrence of {before!r}")
    return text.replace(before, after)


def rewrite(path, before, after):
    path.write_text(replace(path.read_text(), before, after))


def change_span_loop(root, mode):
    path = root / "model.rs"
    text = path.read_text()
    start = text.index("    fn tokenize_spans(")
    end = text.index("    fn init_scratch(", start)
    loop = text[start:end]
    cache_start = loop.index("            let mut placement = None;")
    fold_start = loop.index("            // Cache miss.")
    merge_start = loop.index("            // SAFETY: `cursor` counts what the fast paths wrote.")
    if mode == "foldfirst":
        fold = loop[fold_start:merge_start]
        fold = fold[fold.index("            if let Some(id)"):]
        fold = replace(fold, """                if let Some(cache) = cache_slot.as_deref_mut()
                    && let Some(at) = placement
                {
                    cache.insert(at, std::iter::once(id));
                }
""", "")
        loop = loop[:cache_start] + fold + loop[cache_start:fold_start] + loop[merge_start:]
        comment_start = loop.index("            // The cache goes first.")
        comment_end = loop.index("            let (key, hash)", comment_start)
        loop = loop[:comment_start] + loop[comment_end:]
    elif mode.startswith("skip"):
        threshold = int(mode.removeprefix("skip"))
        loop = replace(loop, "            if let Some(cache) = cache_slot.as_deref_mut() {",
                       f"""            if sequence.len() < {threshold} && let Some(cache) = cache_slot.as_deref_mut() {{""")
    else:
        loop = replace(loop, "        for (span, sequence) in pre_tokens.iter() {",
                       """        let mut stats = [[0u64; 5]; 6];
        for (span, sequence) in pre_tokens.iter() {""")
        loop = replace(loop, "            let mut placement = None;",
                       """            let bucket = match sequence.len() {
                0..=7 => 0, 8..=16 => 1, 17..=32 => 2, 33..=64 => 3, 65..=128 => 4, _ => 5,
            };
            let counts = &mut stats[bucket];
            counts[0] += 1;
            let mut placement = None;""")
        for before, after in (
            ("                    ProbeEmit::Wrote(n) => {", 1),
            ("                    ProbeEmit::Hit(ids) => {", 2),
            ("            if let Some(id) = self.fold_id_keyed(key, hash) {", 3),
            ("            let start = output.len();", 4),
        ):
            depth = 24 if after in (1, 2) else 16 if after == 3 else 12
            loop = replace(loop, before, before + "\n" + " " * depth + f"counts[{after}] += 1;")
        loop = replace(loop, "        Ok(())", '        eprintln!("BPE_SPANS {stats:?}");\n        Ok(())')
    path.write_text(text[:start] + loop + text[end:])


def batch_initial(root):
    pair_map = root / "pair_map.rs"
    rewrite(pair_map, "\n}\n\n#[cfg(test)]\nmod test {", """
    #[inline(always)]
    pub(super) fn get_initial_four(&self, keys: [u64; 4]) -> [u64; 4] {
        let filter_mask = self.reject.len() - 1;
        let slots = keys.map(|key| {
            let hash = filter_hash(key);
            let word = self.reject[(hash >> 12) as usize & filter_mask];
            let bits = (1u64 << (hash & 63)) | (1u64 << ((hash >> 6) & 63));
            if word & bits == bits {
                let slot = self.mphf.index(&splitmix64(key));
                let entry = &self.entries[slot];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: entry points inside the exact table.
                unsafe {
                    std::arch::asm!("prfm pldl1keep, [{entry}]", entry = in(reg) std::ptr::from_ref(entry),
                                    options(nostack, readonly, preserves_flags));
                }
                #[cfg(target_arch = "x86_64")]
                // SAFETY: SSE is available and entry points inside the exact table.
                unsafe {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(entry).cast());
                }
                slot
            } else {
                usize::MAX
            }
        });
        std::array::from_fn(|i| match self.entries.get(slots[i]) {
            Some(entry) if entry.key == keys[i] => entry.val,
            _ => u64::MAX,
        })
    }
}

#[cfg(test)]
mod test {""")
    anchor = "        assert_eq!(table.iter().count(), 3072);"
    rewrite(pair_map, anchor, anchor + """
        for a in [512u64, 1024, 1025] {
            let keys = [a << 32, a << 32 | 1, a << 32 | 65537, a << 32 | 0xffff_ffff];
            assert_eq!(table.get_initial_four(keys), keys.map(|key| table.get(key)));
        }""")
    tables = root / "tables.rs"
    anchor = "    #[inline(always)]\n    pub fn get_value("
    rewrite(tables, anchor, """    #[inline(always)]
    pub(super) fn get_initial_values(&self, pairs: [(u32, u32); 4]) -> [u64; 4] {
        if pairs.iter().all(|&(left, right)| (left | right) >= 512) {
            self.pair_table.get_initial_four(pairs.map(|(left, right)| (u64::from(left) << 32) | u64::from(right)))
        } else {
            pairs.map(|(left, right)| self.get_value(&left, &right))
        }
    }

""" + anchor)

    path = root / "convert.rs"
    text = path.read_text()
    text = replace(text, "    /// Records the looked-up value of the pair the last two symbols form.",
                   "    /// Records the pair the last two symbols form.")
    text = replace(text, "    fn record_pair(&mut self, merge: u64, previous: u32, symbol: u32);",
                   "    fn record_pair(&mut self, tables: &BpeTables, previous: u32, symbol: u32);")
    text = replace(text, """    fn record_pair(&mut self, merge: u64, _previous: u32, _symbol: u32) {
        self.lowest_merge = self.lowest_merge.min(merge);""", """    fn record_pair(&mut self, tables: &BpeTables, previous: u32, symbol: u32) {
        self.lowest_merge = self.lowest_merge.min(tables.get_value(&previous, &symbol));""")
    text = replace(text, "    queue: &'a mut MergeQueue,\n}", """    queue: &'a mut MergeQueue,
    pending: [(u32, u32); 4],
    count: usize,
}""")
    head = next(line for line in text.splitlines() if "SinkMode for QueueSink" in line)
    inherent = head.replace("SinkMode for ", "")
    text = replace(text, head + """
    #[inline(always)]
    fn record_pair(&mut self, merge: u64, previous: u32, symbol: u32) {""", inherent + """
    #[inline(always)]
    fn write_pair(&mut self, merge: u64, previous: u32, symbol: u32) {""")
    anchor = "    #[inline(always)]\n    fn push_symbol(&mut self, _symbol: u32) {}"
    text = replace(text, anchor, """    fn flush_tail(&mut self, tables: &BpeTables) {
        for i in 0..self.count {
            let (left, right) = self.pending[i];
            self.write_pair(tables.get_value(&left, &right), left, right);
        }
    }
}

""" + head + """
    #[inline(always)]
    fn record_pair(&mut self, tables: &BpeTables, previous: u32, symbol: u32) {
        self.pending[self.count] = (previous, symbol);
        self.count += 1;
        if self.count == self.pending.len() {
            let pairs = self.pending;
            for ((left, right), value) in pairs.into_iter().zip(tables.get_initial_values(pairs)) {
                self.write_pair(value, left, right);
            }
            self.count = 0;
        }
    }

""" + anchor)
    text = replace(text, """            let merge = tables.get_value(&self.previous_symbol, &symbol);
            self.mode.record_pair(merge, self.previous_symbol, symbol);""",
                   "            self.mode.record_pair(tables, self.previous_symbol, symbol);")
    text = replace(text, "mode: QueueSink { entries, queue },",
                   "mode: QueueSink { entries, queue, pending: [(0, 0); 4], count: 0 },")
    text = replace(text, "        let last = sink.previous_symbol;",
                   "        sink.mode.flush_tail(&self.tables);\n        let last = sink.previous_symbol;")
    path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stats", "foldfirst", "batchinitial", "skip17"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    bpe = args.source / "tokenizers/tk-encode/src/models/bpe"
    if args.mode == "batchinitial":
        batch_initial(bpe)
    else:
        change_span_loop(bpe, args.mode)
