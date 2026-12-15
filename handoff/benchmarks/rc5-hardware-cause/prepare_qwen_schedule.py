"""Try fixed per-worker shard schedules on the Qwen benchmark baseline."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs"
source = path.read_text()
start = source.index("    let shards = pool.install(|| {", source.index("pub(super) fn tokenize_qwen_chunks"))
end = source.index("    let len = shards.iter().map(Vec::len).sum();", start)
source = source[:start] + """    let tokenize = |chunk: &str, scratch: &mut EncodeScratch| -> Result<Vec<Token>> {
        let EncodeScratch { model, pre_tokens, split } = scratch;
        let chunk = if normalize {
            super::normalize_all(&tokenizer.inner.normalizers, chunk, 0)?
        } else {
            std::borrow::Cow::Borrowed(chunk)
        };
        let pre_tokens = pre_tokenizer.pre_tokens(&chunk, split, pre_tokens)?;
        let mut tokens = Vec::with_capacity(chunk.len() / 3);
        tokenizer.inner.model.tokenize_spans(pre_tokens, model, &mut tokens)?;
        Ok(tokens)
    };
    static SCHEDULE: OnceLock<String> = OnceLock::new();
    let schedule = SCHEDULE.get_or_init(|| std::env::var("HF_BENCH_QWEN_SCHEDULE").unwrap_or_default());
    let shards = if matches!(schedule.as_str(), "contiguous" | "roundrobin" | "atomic") {
        let slots = chunks.len();
        let counter = AtomicUsize::new(0);
        let results = pool.broadcast(|ctx| -> Result<Vec<(usize, Vec<Token>)>> {
            let worker = ctx.index();
            let workers = ctx.num_threads();
            let mut scratch = tokenizer.get_scratch();
            let mut assigned = Vec::with_capacity(slots.div_ceil(workers));
            match schedule.as_str() {
                "contiguous" => {
                    for index in (worker * slots / workers)..((worker + 1) * slots / workers) {
                        assigned.push((index, tokenize(chunks[index], &mut scratch)?));
                    }
                }
                "roundrobin" => {
                    for index in (worker..slots).step_by(workers) {
                        assigned.push((index, tokenize(chunks[index], &mut scratch)?));
                    }
                }
                _ => {
                    loop {
                        let index = counter.fetch_add(1, Ordering::Relaxed);
                        let Some(chunk) = chunks.get(index) else { break };
                        assigned.push((index, tokenize(chunk, &mut scratch)?));
                    }
                }
            }
            Ok(assigned)
        });
        let mut ordered = vec![Vec::new(); slots];
        for batch in results {
            for (index, tokens) in batch? {
                ordered[index] = tokens;
            }
        }
        ordered
    } else {
        pool.install(|| {
            chunks.into_par_iter().map(|chunk| tokenize(chunk, &mut tokenizer.get_scratch()))
                .collect::<Vec<_>>()
        }).into_iter().collect::<Result<Vec<_>>>()?
    };
""" + source[end:]
path.write_text(source)
