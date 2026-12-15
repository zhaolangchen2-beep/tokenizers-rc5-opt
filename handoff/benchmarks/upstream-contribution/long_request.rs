//! Single-request latency with public inputs and untimed serial ID checks.
use std::{env, fs, hint::black_box, time::Instant};

use tk_encode::parallelism::set_max_threads;
use tk_encode::pipeline::{EncodeOptions, Model};

fn slices(text: &str, limit: usize) -> Vec<&str> {
    let mut result = Vec::new();
    let mut start = 0;
    while text.len() - start >= limit {
        let mut end = start + limit;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        assert!(end > start, "document size cannot fit a UTF-8 code point");
        result.push(&text[start..end]);
        start = end;
    }
    result
}

fn id_digest(tokens: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for token in tokens {
        for byte in token.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn main() -> tk_encode::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, corpus, document_bytes, capacity, threads, block] = args.as_slice() else {
        return Err(
            "usage: long_request MODEL CORPUS DOCUMENT_BYTES CACHE_SLOTS THREADS BLOCK".into(),
        );
    };
    let document_bytes: usize = document_bytes.parse()?;
    let capacity: usize = capacity.parse()?;
    let threads: usize = threads.parse()?;
    let block: usize = block.parse()?;
    if document_bytes < 4 || threads == 0 {
        return Err("document size must be at least 4 bytes and threads must be positive".into());
    }

    let text = fs::read_to_string(corpus)?;
    let documents = slices(&text, document_bytes);
    if documents.len() < 2 {
        return Err("the corpus must contain at least two full documents".into());
    }
    let canonical = tk_convert::canonicalize_file(model)?;
    let mut config: serde_json::Value = serde_json::from_str(&canonical)?;
    if config["model"]["type"] != "BPE" {
        return Err("cache capacity is only supported for BPE".into());
    }
    config["model"]["cache_capacity"] = serde_json::Value::from(capacity);
    let options = EncodeOptions::no_specials()
        .without_padding()
        .without_truncation();

    set_max_threads(1);
    let serial = tk_serialize::from_json(&canonical)?;
    let expected = documents
        .iter()
        .map(|document| {
            let mut ids = Vec::new();
            serial.encode_into(document, &options, &mut ids)?;
            Ok(ids.into_iter().map(|token| token.id()).collect::<Vec<_>>())
        })
        .collect::<tk_encode::Result<Vec<_>>>()?;
    drop(serial);

    let load_started = Instant::now();
    let tokenizer = tk_serialize::from_json(&serde_json::to_string(&config)?)?;
    let load_ns = load_started.elapsed().as_nanos();
    let Model::BPE(bpe) = tokenizer.get_model() else {
        return Err("expected the loader to build a BPE model".into());
    };
    assert_eq!(bpe.to_config()?.cache_capacity, capacity);
    set_max_threads(threads);
    let warmup = block % documents.len();
    let warm_ids = tokenizer.encode(documents[warmup], &options).wait()?;
    assert_eq!(warm_ids[0].ids(), &expected[warmup]);
    drop(warm_ids);

    let mut samples = Vec::new();
    for index in (1..documents.len()).map(|i| (i + warmup) % documents.len()) {
        let started = Instant::now();
        let output = tokenizer.encode(documents[index], &options).wait()?;
        let elapsed_ns = started.elapsed().as_nanos();
        let ids = black_box(output[0].ids());
        assert_eq!(ids, &expected[index], "ID mismatch in document {index}");
        samples.push(serde_json::json!({
            "document": index,
            "bytes": documents[index].len(),
            "tokens": ids.len(),
            "ns": elapsed_ns,
            "ids": format!("{:016x}", id_digest(ids)),
        }));
    }
    println!(
        "{}",
        serde_json::json!({
            "block": block,
            "cache_slots": capacity,
            "max_threads": threads,
            "load_ns": load_ns,
            "samples": samples,
        })
    );
    Ok(())
}
