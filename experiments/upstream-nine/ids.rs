use std::io::{self, Write};
use tk_encode::pipeline::EncodeOptions;

fn main() -> tk_encode::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, model, path, bytes, samples] = args.as_slice() else {
        return Err("ids MODEL CORPUS BYTES SAMPLES".into());
    };
    tk_encode::parallelism::set_max_threads(1);
    let tokenizer = tk_serialize::from_json(&tk_convert::canonicalize_file(model)?)?;
    let opts = EncodeOptions::no_specials().without_padding().without_truncation();
    let text = std::fs::read_to_string(path)?;
    let width = bytes.parse::<usize>()?;
    let mut start = 0;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut tokens = Vec::new();
    // Match tokbench latency_documents, including the untimed first document.
    for _ in 0..=samples.parse::<usize>()? {
        let mut end = (start + width).min(text.len());
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start || end - start + 3 < width {
            return Err("insufficient corpus".into());
        }
        tokens.clear();
        tokenizer.encode_into(&text[start..end], &opts, &mut tokens)?;
        out.write_all(&(tokens.len() as u64).to_le_bytes())?;
        for token in &tokens {
            out.write_all(&token.id().to_le_bytes())?;
        }
        start = end;
    }
    out.flush()?;
    Ok(())
}
