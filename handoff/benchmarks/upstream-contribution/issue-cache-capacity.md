# tokbench reports a BPE cache size that the pipeline loader ignores

In tokbench `76d9f254`, the pipeline adapter applies `--cache-capacity` by adding `model.cache_capacity` to canonical JSON. When the adapter is built against Tokenizers `5bd5a429`, `tk_serialize::from_json` accepts the document but its BPE reader leaves the runtime capacity at the default of 65,536 slots. The report still records the requested value.

## Reproduction

1. Convert a BPE tokenizer configuration to canonical JSON with `tk_convert::canonicalize_file`.
2. Set `model.cache_capacity` to 1,024 and load the document with `tk_serialize::from_json`.
3. Match the loaded model as `Model::BPE` and inspect `bpe.to_config()?.cache_capacity`.

Expected configuration for the benchmark is 1,024 slots. The observed value on the pinned upstream loader is 65,536 slots. The same problem affects the capacity value of zero used by the no-cache case.

The Rust `BpeConfig` already exposes this setting. A benchmark should check the effective capacity before timing and fail the cell when the requested value cannot be applied. The experiment uses a loader patch to respect it and tests 0, 1,024, and an absent field. The public configuration interface and limits should be discussed with the maintainers before adopting the experimental JSON field.

[Tokbench adapter](https://github.com/huggingface/tokbench/blob/76d9f254678d52fb7bd8765b7a3af9eb4b91699e/engines/pipeline/src/lib.rs) · [Tokenizers BPE reader](https://github.com/huggingface/tokenizers/blob/5bd5a4299a1da933ea37afd3920e2d987b842ad9/tokenizers/tk-serialize/src/from_json/model.rs)
