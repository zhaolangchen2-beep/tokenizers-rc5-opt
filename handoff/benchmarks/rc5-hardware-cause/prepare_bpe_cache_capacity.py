"""Allow tuning the BPE cache capacity in an isolated benchmark build."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/models/bpe/model.rs"
source = path.read_text()
anchor = """        Self::Scratch {
            symbols: Vec::with_capacity(64),
            queue: QueueScratch::default(),
            word_cache: self.cache_capacity.map(WordCache::new),
        }"""
replacement = """        static CAPACITY: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let capacity = CAPACITY.get_or_init(|| {
            std::env::var("HF_BENCH_BPE_CACHE_CAPACITY").ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|size| (1024..=65536).contains(size) && size.is_power_of_two())
        });
        Self::Scratch {
            symbols: Vec::with_capacity(64),
            queue: QueueScratch::default(),
            word_cache: self.cache_capacity.map(|configured| WordCache::new(capacity.unwrap_or(configured))),
        }"""
if source.count(anchor) != 1:
    raise ValueError("Expected a single BPE cache initializer")
path.write_text(source.replace(anchor, replacement))
