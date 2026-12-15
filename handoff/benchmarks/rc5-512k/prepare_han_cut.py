"""Generate an isolated RC5 Han-boundary experiment on top of splitmix-filter."""
import sys
from pathlib import Path

from prepare_bpe_experiment import Source, splitmix_filter


source = Source(Path(sys.argv[2]))
splitmix_filter(source, False)
if sys.argv[1] == "han-cut":
    rep = source.replace
    (source.bpe / "han_cut.rs").write_bytes(Path(__file__).with_name("han_cut.rs").read_bytes())
    rep("mod.rs", "mod pair_map;", "mod pair_map;\n#[doc(hidden)]\npub mod han_cut;")
    rep("model.rs", "fn content_start(", "pub(super) fn content_start(")
    rep("model.rs", "pub struct BPE {", """pub struct BPE {
    pub(super) han_pair_index: std::sync::OnceLock<Option<super::han_cut::Pairs>>,""")
    rep("serialization.rs", "let mut built = Self {",
        "let mut built = Self {\n            han_pair_index: std::sync::OnceLock::new(),")
    rep("merge_hot_cold_queue.rs", "pub struct QueueScratch {", """pub struct QueueScratch {
    pub(super) han_cuts: Vec<usize>,
    pub(super) han_piece: Vec<u32>,
    pub(super) han_reference: Vec<u32>,""")
    rep("merge_hot_cold_queue.rs", "QueueScratch { entries, queue }", "QueueScratch { entries, queue, .. }")
    rep("convert.rs", "QueueScratch { entries, queue }", "QueueScratch { entries, queue, .. }")
    path = source.bpe / "model.rs"
    data = path.read_text(encoding="utf-8")
    old = "self.merge_word(sequence, symbols, queue);"
    assert data.count(old) == 2
    path.write_text(data.replace(old, "super::han_cut::merge(self, sequence, symbols, queue);"),
                    encoding="utf-8", newline="\n")
    rep("bindings/python/src/compiled.rs", "        match output {\n            Output::Encoding",
        "        tk::models::bpe::han_cut::report();\n        match output {\n            Output::Encoding")
