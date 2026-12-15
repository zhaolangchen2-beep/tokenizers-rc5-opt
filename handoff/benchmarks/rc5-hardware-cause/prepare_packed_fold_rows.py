"""Put a BMP folding bitmap and its prefix count in one word."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe/fold/mod.rs"
source = path.read_text()
width = int(sys.argv[2])
assert width in (8, 16)


def change(before, after):
    global source
    if source.count(before) != 1:
        raise ValueError(f"Expected one anchor in {path}: {before}")
    source = source.replace(before, after)


begin = source.index("/// A bitmap of which codepoints fold")
end = source.index("    /// The symbols of folding codepoints only", begin)
source = source[:begin] + f"""const ROW_WIDTH: usize = {width};
const ROW_COUNT: usize = 65536 / ROW_WIDTH;

/// BMP folding membership and the packed-symbol offset for each row.
pub struct SparseFold {{
    /// Low bits hold the bitmap. High 16 bits hold the number of folds before this row.
    rows: Box<[u32]>,
""" + source[end:]

begin = source.index("        let mut rows = vec![0u64; 1024];")
end = source.index("        let symbols: Vec<u32>", begin)
source = source[:begin] + """        let mut rows = vec![0u32; ROW_COUNT];
        for (codepoint, &symbol) in codepoint_to_symbol.iter().enumerate() {
            if symbol != NO_SYMBOL {
                rows[codepoint / ROW_WIDTH] |= 1u32 << (codepoint % ROW_WIDTH);
            }
        }
        let mut seen = 0u32;
        for row in &mut rows {
            // The last row starts below 65536 even when every codepoint folds.
            let count = row.count_ones();
            *row |= seen << 16;
            seen += count;
        }
""" + source[end:]

change("            row_start: row_start.into_boxed_slice(),\n", "")
change("self.rows.len() * 8 + self.row_start.len() * 4", "self.rows.len() * 4")
change("""        let bits = self.rows.at(row);
        if (bits >> col) & 1 == 0 {
            return NO_SYMBOL;
        }
        let before =
            self.row_start.at(row) as usize + (bits & ((1u64 << col) - 1)).count_ones() as usize;""", """        let position = (row << 6) | col as usize;
        let slot = position % ROW_WIDTH;
        let descriptor = self.rows.at(position / ROW_WIDTH);
        if (descriptor >> slot) & 1 == 0 {
            return NO_SYMBOL;
        }
        let before = (descriptor >> 16) as usize
            + (descriptor & ((1u32 << slot) - 1)).count_ones() as usize;""")
source += """
#[test]
fn bpe_packed_fold_rows_preserve_bmp_upper_boundary_and_misses() {
    let mut values: Vec<u32> = (0..65536).collect();
    for i in (0..65536).step_by(71) {
        values[i] = NO_SYMBOL;
    }
    let fold = SparseFold::compact(&values, &[NO_SYMBOL; 256], AHashMap::new());
    for (i, expected) in values.into_iter().enumerate() {
        assert_eq!(fold.get(i >> 6, (i & 63) as u32), expected);
    }
    let full: Vec<u32> = (0..65536).collect();
    let fold = SparseFold::compact(&full, &[NO_SYMBOL; 256], AHashMap::new());
    assert_eq!(fold.get(1023, 63), 65535);
}
"""
path.write_text(source)
