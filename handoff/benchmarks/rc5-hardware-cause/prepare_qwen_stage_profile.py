"""Instrument stages of the shared Qwen chunk worker in an isolated build."""
from pathlib import Path
import sys


path = Path(sys.argv[1]) / "tokenizers/tk-encode/src/tokenizer/pipeline/parallel.rs"
source = path.read_text()
start = source.index("pub(super) fn tokenize_qwen_chunks")
end = source.index("\n#[test]", start)
function = source[start:end]


def change(before, after):
    global function
    if function.count(before) != 1:
        raise ValueError(f"Expected a single anchor: {before}")
    function = function.replace(before, after)


change("    let mut chunks = Vec::with_capacity(parts);", """    let begin = std::time::Instant::now();
    let mut chunks = Vec::with_capacity(parts);""")
change("    let shards = pool.install(|| {", """    let dispatch = std::time::Instant::now();
    let shards = pool.install(|| {""")
change("                let mut scratch = tokenizer.get_scratch();", """                let start = dispatch.elapsed().as_nanos();
                let mut scratch = tokenizer.get_scratch();""")
change("                let chunk: std::borrow::Cow<'_, str> = if normalize {", """                let pre_nfc = dispatch.elapsed().as_nanos();
                let chunk: std::borrow::Cow<'_, str> = if normalize {""")
change("                let pre_tokens = pre_tokenizer.pre_tokens(&chunk, split, pre_tokens)?;", """                let pre_split = dispatch.elapsed().as_nanos();
                let pre_tokens = pre_tokenizer.pre_tokens(&chunk, split, pre_tokens)?;
                let pre_model = dispatch.elapsed().as_nanos();""")
change("                Ok(tokens)", """                let finish = dispatch.elapsed().as_nanos();
                Ok((tokens, [start, pre_nfc, pre_split, pre_model, finish]))""")
change("            .collect::<Vec<Result<Vec<Token>>>>()", "            .collect::<Vec<Result<_>>>()")
change("    let shards = shards.into_iter().collect::<Result<Vec<_>>>()?;", """    let pool_ns = dispatch.elapsed().as_nanos();
    let prepare_ns = dispatch.duration_since(begin).as_nanos();
    let shards = shards.into_iter().collect::<Result<Vec<_>>>()?;
    let (shards, stages): (Vec<_>, Vec<_>) = shards.into_iter().unzip();
    let join = std::time::Instant::now();""")
change("    Ok(true)", """    let join_ns = join.elapsed().as_nanos();
    eprintln!("QWEN_STAGES {prepare_ns} {pool_ns} {join_ns} {stages:?}");
    Ok(true)""")
path.write_text(source[:start] + function + source[end:])
