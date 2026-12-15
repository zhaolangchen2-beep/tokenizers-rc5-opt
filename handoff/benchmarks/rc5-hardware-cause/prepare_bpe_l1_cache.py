"""Add a 16 KiB per-worker hot tier to an isolated RC5 benchmark checkout."""
import sys
from pathlib import Path


def replace(text, original, replacement):
    if text.count(original) != 1:
        raise ValueError(f"Expected one occurrence of {original!r}")
    return text.replace(original, replacement)


root = Path(sys.argv[1]) / "tokenizers/tk-encode/src"
cache = root / "utils/word_cache.rs"
text = cache.read_text()
text = replace(text, "pub struct WordCache {", """pub struct WordCache {
    hot_ids: Box<[HotId]>,""")
text = replace(text, "impl<'a> WordCache {\n    const EMPTY", """const HOT_SLOTS: usize = 1024;

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct HotId {
    key: u64,
    id: u32,
}

const _: () = assert!(size_of::<HotId>() * HOT_SLOTS == 16 * 1024);

impl<'a> WordCache {
    const EMPTY""")
text = replace(text, "            cached_words: vec![WordCacheSlot::default(); n]", """            hot_ids: vec![HotId::default(); HOT_SLOTS].into_boxed_slice(),
            cached_words: vec![WordCacheSlot::default(); n]""")
text = replace(text, """    pub unsafe fn probe_emit_keyed(&'a self, key: u64, hash: u64, dst: *mut u32) -> ProbeEmit<'a> {
        let placement = placement_from(LookupKey(key), hash, self.placement_mask);""", """    pub unsafe fn probe_emit_keyed(
        &'a mut self,
        key: u64,
        hash: u64,
        packed: bool,
        dst: *mut u32,
    ) -> ProbeEmit<'a> {
        let hot_index = hash as usize & (HOT_SLOTS - 1);
        // Only nonempty, exactly packed words use the hot tier. Zero is the empty key.
        let can_cache_hot = packed && key != 0;
        if can_cache_hot {
            let hot = self.hot_ids[hot_index];
            if hot.key == key {
                // SAFETY: the caller guarantees room for one token.
                unsafe { dst.write(hot.id) };
                return ProbeEmit::Wrote(1);
            }
        }
        let placement = placement_from(LookupKey(key), hash, self.placement_mask);""")
text = replace(text, "        if slot.key == placement.key && !slot.is_spilled() {", """        if slot.key == placement.key && !slot.is_spilled() {
            if can_cache_hot && slot.ids_len == 1 {
                self.hot_ids[hot_index] = HotId { key, id: slot.payload[0] };
            }""")
text += """

#[test]
fn hot_tier_is_exact_and_survives_main_slot_eviction() {
    let mut cache = WordCache::new(65_536);
    let (key, hash) = key_and_hash(b"hot");
    let Lookup::Miss(at) = cache.lookup_keyed(key, hash) else {
        panic!("fresh cache should miss");
    };
    cache.insert(at, std::iter::once(123));
    let mut ids = [0; MAX_INLINE_IDS];
    assert!(matches!(
        unsafe { cache.probe_emit_keyed(key, hash, true, ids.as_mut_ptr()) },
        ProbeEmit::Wrote(1)
    ));
    cache.reset();
    ids.fill(0);
    assert!(matches!(
        unsafe { cache.probe_emit_keyed(key, hash, true, ids.as_mut_ptr()) },
        ProbeEmit::Wrote(1)
    ));
    assert_eq!(ids[0], 123);
    assert!(matches!(
        unsafe { cache.probe_emit_keyed(key, hash, false, ids.as_mut_ptr()) },
        ProbeEmit::Miss(_)
    ));
    let (other_key, _) = key_and_hash(b"mix");
    assert!(matches!(
        unsafe { cache.probe_emit_keyed(other_key, hash, true, ids.as_mut_ptr()) },
        ProbeEmit::Miss(_)
    ));
}
"""
cache.write_text(text)

model = root / "models/bpe/model.rs"
text = model.read_text()
text = replace(text, "cache.probe_emit_keyed(key, hash, dst.cast::<u32>())", """cache.probe_emit_keyed(
                    key,
                    hash,
                    sequence.len() <= crate::vocab::bucket_vocab_store::INLINE_KEY_BYTES,
                    dst.cast::<u32>(),
                )""")
model.write_text(text)
