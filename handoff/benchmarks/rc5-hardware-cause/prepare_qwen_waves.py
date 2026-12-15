"""Apply fixed shard counts and a parallel result copy in a benchmark checkout."""
from pathlib import Path
import sys

path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs"
source = path.read_text()


def replace(before, after):
    global source
    if source.count(before) != 1:
        raise ValueError(before)
    source = source.replace(before, after)


replace("    let parts = (pool.current_num_threads() * 3).min(text.len().div_ceil(shard_bytes));", """    static SHARD_COUNT: OnceLock<Option<usize>> = OnceLock::new();
    let parts = SHARD_COUNT
        .get_or_init(|| {
            std::env::var("HF_BENCH_QWEN_COUNT").ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&count| (16..=112).contains(&count))
        })
        .unwrap_or_else(|| (pool.current_num_threads() * 3).min(text.len().div_ceil(shard_bytes)));""")
replace("""    let shards = shards.into_iter().collect::<Result<Vec<_>>>()?;
    output.reserve(shards.iter().map(Vec::len).sum());
    for shard in shards {
        output.extend(shard);
    }
    Ok(true)""", """    let shards = shards.into_iter().collect::<Result<Vec<_>>>()?;
    let len = shards.iter().map(Vec::len).sum();
    output.reserve(len);
    static PAR_COPY: OnceLock<bool> = OnceLock::new();
    if *PAR_COPY.get_or_init(|| std::env::var("HF_BENCH_QWEN_COPY").as_deref() == Ok("1")) {
        let mut tail = &mut output.spare_capacity_mut()[..len];
        let partitions: Vec<_> = shards.iter().map(|shard| {
            let (part, remaining) = std::mem::take(&mut tail).split_at_mut(shard.len());
            tail = remaining;
            (shard, part)
        }).collect();
        pool.install(|| {
            partitions.into_par_iter().for_each(|(shard, part)| {
                // SAFETY: part is disjoint, the same length as shard, and in the
                // reserved uninitialized tail. The token values are Copy.
                unsafe { std::ptr::copy_nonoverlapping(shard.as_ptr(), part.as_mut_ptr().cast(), part.len()) }
            });
        });
        // SAFETY: the parallel loop has initialized all len tokens.
        unsafe { output.set_len(output.len() + len) };
    } else {
        for shard in shards {
            output.extend(shard);
        }
    }
    Ok(true)""")
path.write_text(source)
