"""Build isolated RC5 BPE experiments with pilot and rejection bits in one word."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil

from prepare_bpe_experiment import Source, diagnostics


VERSION = "2.1.5"
CHECKSUM = "0d2381547e2e36c72a455c1cc418d5c60ecd6e94f4819d7560456108e99a4efa"


def pilot_api(source):
    cache = Path(os.environ["CARGO_HOME"]) / "registry" / "src"
    package, = cache.glob(f"*/ptr_hash-{VERSION}")
    target = source.root / "vendor" / "ptr_hash"
    shutil.copytree(package, target, ignore=shutil.ignore_patterns(".cargo-ok", ".cargo_vcs_info.json"))
    rep = source.replace

    rep("vendor/ptr_hash/src/lib.rs", "    /// Get the index for `key`.\n", """    /// The original pilots in bucket order, for constructing side data.
    pub fn bucket_pilots(&self) -> &[u8] {
        self.pilots.as_ref()
    }

    /// The bucket used by the regular lookup.
    #[inline(always)]
    pub fn bucket_index(&self, key: &Key) -> usize {
        let hx = self.hash_key(key);
        if SINGLE_PART { self.bucket_in_part(hx.high()) } else { self.bucket(hx) }
    }

    /// Query with a caller-supplied pilot, or reject the key at its bucket.
    #[inline(always)]
    pub fn index_with_bucket_pilot(
        &self, key: &Key, read: impl FnOnce(usize) -> Option<u8>,
    ) -> Option<usize> {
        let hx = self.hash_key(key);
        let bucket = if SINGLE_PART { self.bucket_in_part(hx.high()) } else { self.bucket(hx) };
        let pilot = u64::from(read(bucket)?);
        let slot = if SINGLE_PART { self.slot_in_part(hx, pilot) } else { self.slot(hx, pilot) };
        Some(if REMAP && slot >= self.n {
            self.remap.index(slot - self.n) as usize
        } else {
            slot
        })
    }

    /// Get the index for `key`.
""")
    rep("tokenizers/tk-encode/Cargo.toml",
        f'ptr_hash = {{ version = "{VERSION}", default-features = false }}',
        f'ptr_hash = {{ version = "={VERSION}", path = "../../vendor/ptr_hash", default-features = false }}')
    manifest = f'name = "ptr_hash"\nversion = "{VERSION}"\n'
    registry = 'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
    checksum = f'checksum = "{CHECKSUM}"\n'
    for lock in ("tokenizers/Cargo.lock", "bindings/python/Cargo.lock"):
        rep(lock, manifest + registry + checksum, manifest)


def packed_filter(source, width, instrument, more_buckets):
    rep = source.replace
    index_bits = 5 if width == 64 else 4
    second_start = 24 if width == 64 else 8
    mask_bits = width - 8
    if more_buckets:
        rep("pair_map.rs", "        let params = PtrHashParams::default_fast();",
            "        let mut params = PtrHashParams::default_fast();\n        params.lambda = 2.0;")
    rep("pair_map.rs", "use std::cmp;", f"""use std::cmp;

type BucketWord = u{width};
const PILOT_SHIFT: u32 = {mask_bits};

#[inline(always)]
fn reject_bits(hash: u64) -> BucketWord {{
    let first = hash & {(1 << index_bits) - 1};
    let second = {second_start} + ((hash >> {index_bits}) & {(1 << index_bits) - 1});
    (1 << first) | (1 << second)
}}""")
    rep("pair_map.rs", "pub struct MphfMap {", "pub struct MphfMap {\n    buckets: Box<[BucketWord]>,")
    observe = '        eprintln!("BPE_PILOT_BUCKETS {} {}", buckets.len(), std::mem::size_of::<BucketWord>());\n' if instrument else ""
    rep("pair_map.rs", "        let new = Self {", """        let mut buckets: Vec<BucketWord> = mphf.bucket_pilots().iter()
            .map(|&pilot| BucketWord::from(pilot) << PILOT_SHIFT)
            .collect();
        for &hash in &h_keys {
            buckets[mphf.bucket_index(&hash)] |= reject_bits(hash);
        }
""" + observe + """        let new = Self {
            buckets: buckets.into_boxed_slice(),""")
    count = "            super::pair_queue_diag::filtered();\n" if instrument else ""
    rep("pair_map.rs", "        let slot = self.mphf.index(&self.hasher.hash_one(key));", """        let hash = self.hasher.hash_one(key);
        let slot = self.mphf.index_with_bucket_pilot(&hash, |bucket| {
            let word = self.buckets[bucket];
            let bits = reject_bits(hash);
            (word & bits == bits).then_some((word >> PILOT_SHIFT) as u8)
        });
        let Some(slot) = slot else {
""" + count + """            return u64::MAX;
        };""")
    rep("pair_map.rs", "    #[test]\n    fn test_mphf() {", """    #[test]
    fn bpe_packed_pilot_retains_members_and_rejects_non_members() {
        use std::collections::BTreeMap;

        let expected: BTreeMap<u64, u64> = (0..1024u64)
            .map(|i| ((i << 32) | (i * 173 % 1109), ((i + 1) << 32) | (1 << 30) | i))
            .collect();
        let (keys, values) = expected.iter().map(|(&key, &value)| {
            (((key >> 32) as u32, key as u32), value)
        }).unzip();
        let table = MphfMap::build(keys, values);
        for (&key, &value) in &expected {
            assert_eq!(table.get(key), value);
            let hash = table.hasher.hash_one(key);
            assert_eq!(
                table.mphf.index_with_bucket_pilot(&hash, |b| Some((table.buckets[b] >> super::PILOT_SHIFT) as u8)),
                Some(table.mphf.index(&hash)),
            );
            assert_eq!(table.mphf.index_with_bucket_pilot(&hash, |_| None), None);
        }
        for left in 0..1030u64 {
            for right in 0..1120u64 {
                let key = (left << 32) | right;
                assert_eq!(table.get(key), expected.get(&key).copied().unwrap_or(u64::MAX));
            }
        }
        assert_eq!(table.iter().collect::<BTreeMap<_, _>>(), expected);
        assert_eq!(MphfMap::build(vec![], vec![]).get(0), u64::MAX);
    }

    #[test]
    fn test_mphf() {""")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("variant", choices=("pilot64", "pilot32", "pilot32-more",
                                            "diagnostics-pilot64", "diagnostics-pilot32", "diagnostics-pilot32-more"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = Source(args.source)
    instrument = args.variant.startswith("diagnostics-")
    pilot_api(source)
    if instrument:
        diagnostics(source)
    packed_filter(source, 64 if args.variant.endswith("64") else 32, instrument, args.variant.endswith("-more"))
