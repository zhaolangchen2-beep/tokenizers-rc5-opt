"""Add long-segment phase timers to a private copy of the combined RC5 source."""
import sys
from pathlib import Path


def change(file, before, after):
    data = file.read_text()
    if data.count(before) != 1:
        raise ValueError(f"Expected unique anchor: {file}: {before}")
    file.write_text(data.replace(before, after))


root = Path(sys.argv[1]) / "tokenizers/tk-encode/src/tokenizer/pipeline"
mod = root / "mod.rs"
par = root / "parallel.rs"
change(mod, "    fn encode_sequence_into(", """    fn encode_sequence_into(""")
change(mod, "                    let normalized =\n                        normalize_all", """                    let timer = (chunk.len() >= 8192).then(std::time::Instant::now);
                    let normalized =
                        normalize_all""")
change(mod, "                    // Extract special tokens from the normalized input", """                    if let Some(start) = timer {
                        eprintln!("PHASE norm {} {}", chunk.len(), start.elapsed().as_nanos());
                    }
                    // Extract special tokens from the normalized input""")
change(mod, "                                let pre_tokens = self.inner.pre_tokenizer.pre_tokens(", """                                let timer = (normalized_chunk.len() >= 8192).then(std::time::Instant::now);
                                let pre_tokens = self.inner.pre_tokenizer.pre_tokens(""")
change(mod, "                                #[cfg(feature = \"parallelism\")]\n                                if let Some(pool)", """                                if let Some(start) = timer {
                                    eprintln!("PHASE pretok {} {}", normalized_chunk.len(), start.elapsed().as_nanos());
                                }
                                #[cfg(feature = "parallelism")]
                                if let Some(pool)""")
change(mod, "                                output.reserve(pre_tokens.spans().len());", """                                let timer = (normalized_chunk.len() >= 8192).then(std::time::Instant::now);
                                output.reserve(pre_tokens.spans().len());""")
change(mod, "                                    model_scratch,\n                                    output,\n                                )?;", """                                    model_scratch,
                                    output,
                                )?;
                                if let Some(start) = timer {
                                    eprintln!("PHASE serial {} {}", normalized_chunk.len(), start.elapsed().as_nanos());
                                }""")
change(par, "    let shards: Result<Vec<Vec<Token>>> = pool.install(|| {", """    let epoch = std::time::Instant::now();
    let shards: Result<Vec<_>> = pool.install(|| {""")
change(par, "            .map(|range| {\n                let mut scratch", """            .map(|range| {
                let t0 = epoch.elapsed().as_nanos();
                let mut scratch""")
change(par, "                Ok(tokens)\n            })", """                let t1 = epoch.elapsed().as_nanos();
                Ok((tokens, t0, t1))
            })""")
change(par, "    let shards = shards?;\n    output.reserve(shards.iter().map(Vec::len).sum());\n    for shard in shards {\n        output.extend(shard);\n    }", """    let pool_ns = epoch.elapsed().as_nanos();
    let shards = shards?;
    let timeline: Vec<_> = shards.iter().map(|(_, begin, end)| (*begin, *end)).collect();
    let join_start = std::time::Instant::now();
    output.reserve(shards.iter().map(|(tokens, _, _)| tokens.len()).sum());
    for (shard, _, _) in shards {
        output.extend(shard);
    }
    let concat_ns = join_start.elapsed().as_nanos();
    eprintln!("PHASE pool {bytes} {pool_ns} {concat_ns} {timeline:?}");""")
