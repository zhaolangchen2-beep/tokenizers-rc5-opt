"""Generate an isolated build with hardware prefetch of upcoming cold entries."""
from pathlib import Path
import sys


source = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe/merge_hot_cold_queue.rs"
distance = int(sys.argv[2])
assert distance in (4, 12)
text = source.read_text()


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(old)
    text = text.replace(old, new)


replace("queue.pop() {", "queue.pop_prefetch(entries) {")
replace("    fn pop(&mut self) -> Option<u64> {", """    fn pop_prefetch(&mut self, entries: &[Entry]) -> Option<u64> {""")
replace("            self.cold_cursor += 1;", f"""            self.cold_cursor += 1;
            if let Some(key) = self.cold.get(self.cold_cursor + {distance - 1}) {{
                if let Some(entry) = entries.get(*key as u32 as usize) {{
                    prefetch_entry(entry);
                }}
            }}""")
replace("// Binary heap vendored", """#[inline(always)]
fn prefetch_entry(entry: &Entry) {
    #[cfg(target_arch = "aarch64")]
    // The reference points to a live arena entry. PRFM does not read into a Rust value.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{addr}]", addr = in(reg) std::ptr::from_ref(entry),
                       options(readonly, nostack, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SSE is available on x86_64 and the address points to a live arena entry.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
            std::ptr::from_ref(entry).cast(),
        );
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = entry;
}

// Binary heap vendored""")
text = text.replace("queue.pop(),", "queue.pop_prefetch(&[]),")
source.write_text(text)
