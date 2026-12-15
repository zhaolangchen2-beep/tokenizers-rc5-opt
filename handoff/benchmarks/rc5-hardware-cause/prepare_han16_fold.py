"""Try a 16-bit Han fold table with a sparse fallback for wide IDs."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()


def replace(before, after):
    global source
    if source.count(before) != 1:
        raise ValueError(before)
    source = source.replace(before, after)


replace("pub struct SparseFold {", """pub struct SparseFold {
    han: Box<[u16]>,""")
replace("            rows: rows.into_boxed_slice(),", """            han: codepoint_to_symbol[0x4e00..0xa000].iter()
                .map(|&symbol| u16::try_from(symbol).unwrap_or(u16::MAX))
                .collect(),
            rows: rows.into_boxed_slice(),""")
replace("""            3 => self.get(
                (((lead & 0x0F) as usize) << 6) | (bytes.at(start + 1) & 0x3F) as usize,
                (bytes.at(start + 2) & 0x3F) as u32,
            ),""", """            3 => {
                let row = (((lead & 0x0F) as usize) << 6) | (bytes.at(start + 1) & 0x3F) as usize;
                let col = (bytes.at(start + 2) & 0x3F) as u32;
                let index = ((row << 6) | col as usize).wrapping_sub(0x4e00);
                if let Some(&symbol) = self.han.get(index) {
                    if symbol != u16::MAX {
                        return u32::from(symbol);
                    }
                }
                self.get(row, col)
            },""")
path.write_text(source)
