//! tk-serialize example. Binary output per pass: elapsed ns, payload length, framed IDs.
use std::io::{self, Write};
use std::time::Instant;
use tk_encode::pipeline::EncodeOptions;

fn main() -> tk_encode::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, model, path] = args.as_slice() else {
        return Err("long_run MODEL CORPUS".into());
    };
    tk_encode::parallelism::set_max_threads(1);
    let tokenizer = tk_serialize::from_json(&tk_convert::canonicalize_file(model)?)?;
    let opts = EncodeOptions::no_specials().without_padding().without_truncation();
    let text = std::fs::read_to_string(path)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut tokens = Vec::new();
    let mut framed = Vec::new();
    for _ in 0..3 {
        framed.clear();
        let mut start = 0;
        let mut ns = 0u64;
        while start < text.len() {
            let mut end = (start + 10 * 1024).min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            tokens.clear();
            let now = Instant::now();
            tokenizer.encode_into(&text[start..end], &opts, &mut tokens)?;
            ns += now.elapsed().as_nanos() as u64;
            framed.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
            for token in &tokens {
                framed.extend_from_slice(&token.id().to_le_bytes());
            }
            start = end;
        }
        out.write_all(&ns.to_le_bytes())?;
        out.write_all(&(framed.len() as u64).to_le_bytes())?;
        out.write_all(&framed)?;
        out.flush()?;
    }
    Ok(())
}
