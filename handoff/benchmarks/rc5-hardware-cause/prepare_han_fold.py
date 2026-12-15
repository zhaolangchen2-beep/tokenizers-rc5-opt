"""Use a dense CJK fold table in an isolated AArch64 build."""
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
    #[cfg(target_arch = "aarch64")]
    han: Box<[u32]>,""")
replace("            rows: rows.into_boxed_slice(),", """            #[cfg(target_arch = "aarch64")]
            han: codepoint_to_symbol[0x4e00..0xa000].into(),
            rows: rows.into_boxed_slice(),""")
replace("""            3 => self.get(
                (((lead & 0x0F) as usize) << 6) | (bytes.at(start + 1) & 0x3F) as usize,
                (bytes.at(start + 2) & 0x3F) as u32,
            ),""", """            3 => {
                let row = (((lead & 0x0F) as usize) << 6) | (bytes.at(start + 1) & 0x3F) as usize;
                let col = (bytes.at(start + 2) & 0x3F) as u32;
                #[cfg(target_arch = "aarch64")]
                {
                    let index = ((row << 6) | col as usize).wrapping_sub(0x4e00);
                    if index < 0x5200 {
                        return self.han.at(index);
                    }
                }
                self.get(row, col)
            },""")
path.write_text(source)
