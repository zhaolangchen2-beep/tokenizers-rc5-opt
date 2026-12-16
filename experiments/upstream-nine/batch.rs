//! Untimed per-document checks alongside a fixed-budget native batch probe.
use std::time::Instant;
use tk_encode::pipeline::EncodeOptions;

fn main() -> tk_encode::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, model, directory] = args.as_slice() else {
        return Err("batch MODEL FIXTURES".into());
    };
    tk_encode::parallelism::set_max_threads(4);
    let canonical = tk_convert::canonicalize_file(model)?;
    let reference = tk_serialize::from_json(&canonical)?;
    let opts = EncodeOptions::no_specials().without_padding().without_truncation();
    for language in ["chinese", "english", "mixed"] {
        let text = std::fs::read_to_string(format!("{directory}/{language}.txt"))?;
        for (width, batches) in [(512, 250), (16384, 62), (262144, 3)] {
            let tokenizer = tk_serialize::from_json(&canonical)?;
            let mut start = 0;
            let mut elapsed = 0;
            let mut tokens = 0;
            for batch in 0..=batches {
                let mut docs = Vec::new();
                for _ in 0..4 {
                    let mut end = start + width;
                    if end > text.len() {
                        return Err("insufficient input".into());
                    }
                    while !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    docs.push(text[start..end].to_owned());
                    start = end;
                }
                let inputs = docs.clone();
                let now = Instant::now();
                let encoded = tokenizer.encode(inputs, &opts).wait()?;
                let ns = now.elapsed().as_nanos();
                assert_eq!(encoded.len(), docs.len());
                for (doc, result) in docs.iter().zip(&encoded) {
                    let mut expected = Vec::new();
                    reference.encode_into(doc, &opts, &mut expected)?;
                    assert!(expected.iter().map(|t| t.id()).eq(result.ids().iter().copied()));
                    if batch != 0 {
                        tokens += result.ids().len();
                    }
                }
                if batch != 0 {
                    elapsed += ns;
                }
            }
            println!("{language} {width} {batches} {tokens} {elapsed}");
        }
    }
    Ok(())
}
