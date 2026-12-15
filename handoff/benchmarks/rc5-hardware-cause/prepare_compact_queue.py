"""Generate a BPE queue with narrow links and a full-width fallback."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe"
queue = root / "merge_hot_cold_queue.rs"
convert = root / "convert.rs"
model = root / "model.rs"


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"{path}: {old}")
    path.write_text(source.replace(old, new))


replace(queue, """/// No entry, which is what the links of the pairs at both ends of the word hold.
const NONE: u32 = u32::MAX;""", """/// One index into the entry arena, with the largest value reserved for no neighbor.
pub(super) trait Link: Copy + Eq {
    const NONE: Self;
    fn from_index(index: usize) -> Self;
    fn index(self) -> usize;
}

impl Link for u16 {
    const NONE: Self = u16::MAX;
    #[inline(always)]
    fn from_index(index: usize) -> Self {
        index as Self
    }
    #[inline(always)]
    fn index(self) -> usize {
        self as usize
    }
}

impl Link for u32 {
    const NONE: Self = u32::MAX;
    #[inline(always)]
    fn from_index(index: usize) -> Self {
        index as Self
    }
    #[inline(always)]
    fn index(self) -> usize {
        self as usize
    }
}""")
replace(queue, """pub fn merge_with_queue(tables: &BpeTables, symbols: &mut Vec<u32>, scratch: &mut QueueScratch) {
    let QueueScratch { entries, queue } = scratch;""", """pub(super) fn merge_with_queue<I: Link>(
    tables: &BpeTables, symbols: &mut Vec<u32>, entries: &mut [Entry<I>], queue: &mut MergeQueue,
) {""")
replace(queue, "    let mut leftmost = 0u32;", "    let mut leftmost = I::from_index(0);")
replace(queue, "    let mut index = leftmost as usize;", "    let mut index = leftmost.index();")
replace(queue, """        match entries[index].right_pair_index {
            NONE => break,
            next => index = next as usize,
        }""", """        let next = entries[index].right_pair_index;
        if next == I::NONE {
            break;
        }
        index = next.index();""")
replace(queue, "    pub(crate) entries: Vec<Entry>,", """    pub(super) entries: Vec<Entry<u16>>,
    pub(super) wide_entries: Vec<Entry<u32>>,""")
replace(queue, "pub(crate) struct Entry {", "pub(super) struct Entry<I> {")
replace(queue, "pub left_pair_index: u32,", "pub left_pair_index: I,")
replace(queue, "pub right_pair_index: u32,", "pub right_pair_index: I,")
replace(queue, "impl Entry {", "impl<I: Link> Entry<I> {")
replace(queue, "entries: &mut [Entry]", "entries: &mut [Entry<I>]")
for field in ("left_pair_index", "right_pair_index"):
    replace(queue, f"self.{field} as usize", f"self.{field}.index()")
    replace(queue, f"self.{field} as u64", f"self.{field}.index() as u64")
source = queue.read_text()
source = source.replace("== NONE", "== I::NONE").replace("!= NONE", "!= I::NONE")
queue.write_text(source)

replace(convert, "{Entry, MergeQueue, QueueScratch}", "{Entry, Link, MergeQueue}")
replace(convert, "struct QueueSink<'a> {\n    entries: &'a mut Vec<Entry>,",
        "struct QueueSink<'a, I> {\n    entries: &'a mut Vec<Entry<I>>,")
replace(convert, "impl SinkMode for QueueSink<'_> {", "impl<I: Link> SinkMode for QueueSink<'_, I> {")
replace(convert, "        let index = self.entries.len() as u32;", "        let index = self.entries.len();")
replace(convert, "left_pair_index: index.wrapping_sub(1),", "left_pair_index: I::from_index(index.wrapping_sub(1)),")
replace(convert, "right_pair_index: index + 1,", "right_pair_index: I::from_index(index + 1),")
replace(convert, "pub(super) fn convert_queue(", "pub(super) fn convert_queue<I: Link>(")
replace(convert, """        scratch: &mut QueueScratch,
    ) {
        let QueueScratch { entries, queue } = scratch;""", """        entries: &mut Vec<Entry<I>>,
        queue: &mut MergeQueue,
    ) {""")
replace(convert, "entry.right_pair_index = u32::MAX", "entry.right_pair_index = I::NONE")
replace(model, """            self.convert_queue(sequence, symbols, queue_scratch);
            merge_with_queue(&self.tables, symbols, queue_scratch);""", """            let queue = &mut queue_scratch.queue;
            // Every symbol consumes at least one source byte, so the byte length
            // bounds all entry indices, including the temporary final link.
            if sequence.len() <= usize::from(u16::MAX) {
                let entries = &mut queue_scratch.entries;
                self.convert_queue(sequence, symbols, entries, queue);
                merge_with_queue(&self.tables, symbols, entries, queue);
            } else {
                let entries = &mut queue_scratch.wide_entries;
                self.convert_queue(sequence, symbols, entries, queue);
                merge_with_queue(&self.tables, symbols, entries, queue);
            }""")
