"""Generate isolated RC5 BPE table layout and filter-size candidates."""
import argparse
from pathlib import Path


def replace(path, before, after):
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f"{path}: expected one occurrence of {before!r}")
    path.write_text(source.replace(before, after))


def rank_order(path):
    replace(path, """        let mut top_values = Vec::with_capacity(live);
        for (slot, &value) in top_merges.iter().enumerate() {
            if value != u64::MAX {
                top_index[slot] = top_values.len() as u16;
                top_values.push(value);
            }
        }""", """        let mut live_slots: Vec<_> = top_merges.iter().enumerate()
            .filter_map(|(slot, &value)| (value != u64::MAX).then_some((value, slot)))
            .collect();
        // The packed value starts with the merge rank.
        live_slots.sort_unstable();
        let mut top_values = Vec::with_capacity(live);
        for (value, slot) in live_slots {
            top_index[slot] = top_values.len() as u16;
            top_values.push(value);
        }""")
    anchor = "        assert_eq!(&*tables.unmap, &[0, 1, 2, 3]);"
    replace(path, anchor,
            anchor + "\n        assert_eq!(tables.merge_list(), vec![(0, 0, 1), (1, 3, 0)]);")
    with path.open("a") as stream:
        stream.write("""

#[test]
fn dense_values_follow_rank_when_grid_order_differs() {
    let vocab: Vocab = ["a", "b", "c", "d", "ab", "cd"]
        .into_iter().enumerate().map(|(id, text)| (text.to_string(), id as u32)).collect();
    let merges = MergeMap::from_iter([((0, 1), (1, 4)), ((2, 3), (0, 5))]);
    let (tables, _) = BpeTables::build(&vocab, merges, true);
    assert_eq!(tables.top_values[0] >> 32, 0);
    assert_eq!(tables.get_value(&0, &1) >> 32, 1);
    assert_eq!(tables.get_value(&2, &3) >> 32, 0);
    assert_eq!(tables.merge_list(), vec![(0, 2, 3), (1, 0, 1)]);
}
""")


def cap_filter(path, kib):
    anchor = "        let words = keys.len().div_ceil(8).max(1).next_power_of_two();"
    replace(path, anchor, f"""        const WORD_CAP: usize = {kib} * 1024 / size_of::<u64>();
        let words = keys.len().div_ceil(8).max(1).next_power_of_two().min(WORD_CAP);""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rankvalues", "filter128", "filter64"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    bpe = args.source / "tokenizers/tk-encode/src/models/bpe"
    if args.mode == "rankvalues":
        rank_order(bpe / "tables.rs")
    else:
        cap_filter(bpe / "pair_map.rs", int(args.mode.removeprefix("filter")))
