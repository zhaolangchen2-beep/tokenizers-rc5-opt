"""Prepare incremental RC5 experiments on the splitmix-filter baseline."""

from pathlib import Path
import sys

from prepare_bpe_experiment import Source, splitmix_filter
from prepare_next_round import carry


QUEUE = "merge_hot_cold_queue.rs"


def stores(source):
    for side in ("left", "right"):
        source.replace(QUEUE, f"            {side}_pair.merged_symbol = (merge & ID_MASK) as u32;\n", "")
        source.replace(QUEUE, f"            if merge != NO_MERGE {{\n                queue.push((merge & RANK_MASK) | self.{side}_pair_index as u64)",
                       f"            if merge != NO_MERGE {{\n                {side}_pair.merged_symbol = (merge & ID_MASK) as u32;\n                queue.push((merge & RANK_MASK) | self.{side}_pair_index as u64)")


def small_heap(source):
    rep = source.replace
    rep(QUEUE, "    hot: Vec<u64>,", "    hot: Vec<u64>,\n    hot_single: Option<u64>,")
    rep(QUEUE, "        self.hot.clear();", "        self.hot.clear();\n        self.hot_single = None;")
    rep(QUEUE, "        heappush(&mut self.hot, key);", """        if !self.hot.is_empty() {
            heappush(&mut self.hot, key);
        } else if let Some(previous) = self.hot_single.take() {
            self.hot.extend([previous.min(key), previous.max(key)]);
        } else {
            self.hot_single = Some(key);
        }""")
    rep(QUEUE, "self.hot.first().copied().unwrap_or(EMPTY_KEY)",
        "self.hot_single.or_else(|| self.hot.first().copied()).unwrap_or(EMPTY_KEY)")
    rep(QUEUE, "            Some(heappop(&mut self.hot))", """            if let Some(single) = self.hot_single.take() {
                return Some(single);
            }
            let head = heappop(&mut self.hot);
            if self.hot.len() == 1 {
                self.hot_single = self.hot.pop();
            }
            Some(head)""")
    path = source.bpe / QUEUE
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write("""
#[test]
fn hot_single_queue_preserves_order_across_spills() {
    let mut queue = MergeQueue::default();
    queue.push_cold(8);
    queue.push(12);
    queue.push(10);
    assert_eq!(queue.pop(), Some(8));
    assert_eq!(queue.pop(), Some(10));
    queue.push(4);
    queue.push(7);
    assert_eq!(queue.pop(), Some(4));
    assert_eq!(queue.pop(), Some(7));
    assert_eq!(queue.pop(), Some(12));
    assert_eq!(queue.pop(), None);
    queue.push(2);
    queue.clear(0);
    assert_eq!(queue.pop(), None);
}
""")


def ascii_carry(source):
    rep = source.replace
    convert = source.bpe / "convert.rs"
    original = convert.read_text(encoding="utf-8")
    begin = original.index("struct MultipassSink")
    end = original.index("/// The pair entries", begin)
    plain_sink = original[begin:end].replace("MultipassSink", "PlainMultipassSink")
    begin = original.index("    pub(super) fn convert_multipass")
    end = original.index("    pub(super) fn convert_queue", begin)
    plain_fn = original[begin:end].replace("convert_multipass", "convert_multipass_plain").replace(
        "MultipassSink", "PlainMultipassSink")
    (source.bpe / "merge_multipass_plain.rs").write_bytes((source.bpe / "merge_multipass.rs").read_bytes())
    carry(source)
    rep("mod.rs", "mod merge_multipass;", "mod merge_multipass;\nmod merge_multipass_plain;")
    rep("convert.rs", "struct MultipassSink", plain_sink + "struct MultipassSink")
    rep("convert.rs", "    pub(super) fn convert_queue", plain_fn + "    pub(super) fn convert_queue")
    rep("model.rs", "        } else {\n            let values = &mut queue_scratch.pair_values;",
        """        } else if bytes[content_start(bytes)].is_ascii() {
            let values = &mut queue_scratch.pair_values;""")
    rep("model.rs", "merge_multipass(&self.tables, symbols, values, first_merge);",
        """merge_multipass(&self.tables, symbols, values, first_merge);
        } else {
            let first_merge = self.convert_multipass_plain(sequence, symbols);
            super::merge_multipass_plain::merge_multipass(&self.tables, symbols, first_merge);""")


def counters(source):
    rep = source.replace
    (source.bpe / "incremental_counts.rs").write_bytes(Path(__file__).with_name("incremental_counts.rs").read_bytes())
    rep("mod.rs", "mod pair_map;", "mod pair_map;\n#[doc(hidden)]\npub mod incremental_counts;")
    rep(QUEUE, "        heappush(&mut self.hot, key);",
        "        super::incremental_counts::heap(0, self.hot.len());\n        heappush(&mut self.hot, key);")
    rep(QUEUE, "            Some(heappop(&mut self.hot))",
        "            super::incremental_counts::heap(1, self.hot.len());\n            Some(heappop(&mut self.hot))")
    rep("model.rs", "                    ProbeEmit::Wrote(n) => {",
        "                    ProbeEmit::Wrote(n) => {\n                        super::incremental_counts::kind(0);")
    rep("model.rs", "                    ProbeEmit::Hit(ids) => {",
        "                    ProbeEmit::Hit(ids) => {\n                        super::incremental_counts::kind(0);")
    rep("model.rs", "                unsafe { dst.write(Token::from(id)) };",
        "                super::incremental_counts::kind(1);\n                unsafe { dst.write(Token::from(id)) };")
    rep("model.rs", "            let start = output.len();\n            self.merge_word(sequence, symbols, queue);",
        "            let start = output.len();\n            super::incremental_counts::merge(sequence);\n            self.merge_word(sequence, symbols, queue);")
    rep("bindings/python/src/compiled.rs", "        let encoding = py\n            .detach(|| self.encode_one(input, &options))",
        "        tk::models::bpe::incremental_counts::start();\n        let encoding = py\n            .detach(|| self.encode_one(input, &options))")
    rep("bindings/python/src/compiled.rs", "        match output {\n            Output::Encoding",
        "        tk::models::bpe::incremental_counts::report();\n        match output {\n            Output::Encoding")


def combined(source):
    small_heap(source)
    ascii_carry(source)


def shared_cache(source):
    rep = source.replace
    rep("model.rs", "pub struct BPE {", """pub struct BPE {
    pub(super) calibration_cache: std::sync::OnceLock<HashMap<String, Vec<u32>>>,""")
    rep("serialization.rs", "        let mut built = Self {", """        let mut built = Self {
            calibration_cache: std::sync::OnceLock::new(),""")
    rep("model.rs", "impl BPE {", """impl BPE {
    fn calibrated_words(&self) -> &HashMap<String, Vec<u32>> {
        self.calibration_cache.get_or_init(|| {
            let Some(path) = std::env::var_os("RC5_CALIBRATION_WORDS") else {
                return HashMap::new();
            };
            let contents = std::fs::read_to_string(path).expect("calibration file");
            let mut scratch = QueueScratch::default();
            let mut symbols = Vec::new();
            contents.lines().take(2048).map(|line| {
                let bytes = (0..line.len()).step_by(2).map(|pos| {
                    u8::from_str_radix(&line[pos..pos + 2], 16).expect("hex calibration entry")
                }).collect();
                let word = String::from_utf8(bytes).expect("UTF-8 calibration entry");
                assert!(!word.is_empty());
                self.merge_word(&word, &mut symbols, &mut scratch);
                let ids = symbols.iter().map(|&symbol| self.tables.unmap[symbol as usize]).collect();
                (word, ids)
            }).collect()
        })
    }
""")
    rep("model.rs", "        let mut cache_slot = word_cache.as_mut();",
        "        let mut cache_slot = word_cache.as_mut();\n        let shared = self.calibrated_words();")
    rep("model.rs", "            self.merge_word(sequence, symbols, queue);", """            if let Some(ids) = shared.get(sequence) {
                output.extend(ids.iter().copied().map(Token::from));
            } else {
                self.merge_word(sequence, symbols, queue);
                output.extend(symbols.iter().map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))));
            }""")
    rep("model.rs", """            output.extend(
                symbols
                    .iter()
                    .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
            );
""", "")


if __name__ == "__main__":
    variant, root = sys.argv[1:]
    source = Source(Path(root))
    splitmix_filter(source, False)
    {"neighbour-stores": stores, "hot-single": small_heap, "carry-ascii": ascii_carry,
     "diagnostics-incremental": counters, "shared-words": shared_cache, "combined-bpe": combined}[variant](source)
