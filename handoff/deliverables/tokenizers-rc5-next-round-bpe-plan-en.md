# Tokenizers RC5: cold-pair lookup — next-round experiment plan

Dec 1, 2026 · @Ryan

## Summary

Try **pass-carried pair values in multipass** first. RC5's multipass sweep looks up every pair again on every pass, even pairs that have not changed since the previous pass. Keeping each pair's value in a small scratch array removes those repeat lookups. The change is exact by construction, and lookup counters alone put an upper bound on its gain before any timing run.

Five mechanisms, ranked by expected gain × confidence ÷ effort. None has been measured. Every gain below is an upper bound that depends on counts round 1 has to collect.

| Rank | Idea | Mechanism | Main target | Effort |
| --- | --- | --- | --- | --- |
| 1 | Pass-carried pair values | Removes repeat lookups | Multipass path, both workloads, cold misses in particular | Small (one file, one scratch vec) |
| 2 | Operand-role bits carried in symbols | Exact rejection with no hash and no table load | Cold misses (workload 1), neighbor rewrites | Small to medium |
| 3 | Id-band warm tier | Smaller working set for true hits, with exact routing | True hits after filtering, skewed access (workload 2) | Medium |
| 4 | Quotiented cache-line table | One dependent load instead of two, 8-byte entries | Hits and misses, uniform access, multiple threads | Large |
| 5 | Lazy neighbor resolution | Skips neighbor lookups that are superseded before they are used | Hot/cold queue, long words | Medium; measure the bound first |

The baselines already considered (negative cache, rejection filters, cutoff tuning, left/right interleave) stay as controls. Ideas 2 and 3 say where each one composes with them.

## Where the cost is today

A cold lookup in RC5 is a chain of two dependent loads behind a hash, and a miss costs as much as a hit. That is because a key outside the set still lands on a real slot owned by another key. The chain in `MphfMap::get` (pair\_map.rs):

1. AHash the packed `a << 32 | b` key. This is ALU work only. Which AHash path you get depends on the ahash version and on whether `aes` is a compile-time target feature. On a generic `aarch64-unknown-linux-gnu` build, expect the folded-multiply fallback. Confirm in the disassembly: look for `aese`/`aesmc` versus `umulh`.
2. PtrHash picks a bucket from the hash and loads that bucket's 1-byte pilot. This is **dependent load #1**, into roughly 2.67 bits per key for `FastPtrHash`.
3. Mix the pilot into the hash, reduce to a slot, and load the 16-byte `Slot`. This is **dependent load #2**, into 16 B × `max_index`.
4. Compare the full key, then return `val` or `u64::MAX`.

Working set: n\_cold × 16 B / α of slots plus about n\_cold × 0.33 B of pilots. Llama-3 has 280,147 merges; the share outside the 512 × 512 grid is not in the excerpts, so call it n\_cold ≤ 280K. That puts the slot array at up to about 4.5 MB and the pilots at about 90 KB. The slot array is larger than a typical per-core L2, so with uniform access most slot loads go to the LLC or DRAM. With several threads they also compete for the shared LLC.

### Lookup call sites

Each proposal acts on a different call site, so round 1 counts lookups per call site and per outcome class: grid hit, grid miss, cold hit, cold miss, plus filter reject in arms that run a filter.

| Call site | Code | Lookups per word | Ideas that act on it |
| --- | --- | --- | --- |
| Initial pairs, multipass | `convert.rs` `SymbolSink::push` → `MultipassSink::record_pair` | n − 1 (only the minimum is kept) | 1 (keep the values), 2, 3, 4 |
| Multipass sweep | `merge_multipass.rs` `MergeState::step` | one per pair, every pass | 1 (removes them) |
| Multipass write after a merge | `MergeState::write` with `cached_pair_value = None` | 1 per merge | 2, 3, 4 |
| Initial pairs, queue | `convert.rs` `QueueSink::record_pair` | n − 1 | 2, 3, 4 |
| Left neighbor rewrite | `merge_hot_cold_queue.rs` `Entry::rewrite_neighbours` | ≤ 1 per merge | 2, 3, 4, 5 |
| Right neighbor rewrite | same | ≤ 1 per merge | 2, 3, 4, 5 |

One thing in the RC5 code stands out. Multipass conversion looks up every initial pair and keeps only the minimum, and pass 1 then looks the same pairs up again. Every later pass re-looks-up every pair that survived unchanged. In workload 1 that means the same cold misses are paid again on every pass. That is the cost the thread-local negative cache was absorbing on this path.

## Ranked proposals

Each gain is written as an upper bound, in terms of lookup counts and per-lookup costs that round 1 measures. Below, C\_cold means measured cycles per cold lookup, taken separately for hits and misses from the microbenchmark.

### 1. Pass-carried pair values in multipass (removes lookups)

- **Mechanism.** Keep a `pair_values: Vec<u64>` beside `symbols`, where `pair_values[i]` holds `get_value(symbols[i], symbols[i+1])`. Conversion fills it instead of keeping only the minimum. Each pass reads values from it rather than calling `get_value`, and writes them back in place as it goes. A table lookup is left only for a pair that contains a freshly merged product.
- **Implementation point.** `merge_multipass.rs`: `MergeState::step` reads `pair_values[read_cursor]`, and `write` stores into `pair_values[write_cursor - 1]`. `convert.rs`: `MultipassSink::record_pair` pushes the value. `model.rs`: `BpeScratch` gains the vec and `merge_word` passes it in. In-place writing is safe because the write index is always below the read index.
- **Work removed.** Every `step` lookup, which is one per surviving pair per pass. That includes pass 1, which today repeats every lookup the conversion just made. Only new-pair lookups remain, at about 2 per merge, which is the same number RC5 already pays in `write`.
- **Illustration (not measured).** Take a 10-symbol word that needs 5 single-merge passes. That is about 9 conversion lookups, about 35 sweep lookups and about 10 new-pair lookups today, roughly 54 in all. With pass-carried values it is roughly 19.
- **Conditions.** Words routed to multipass (≤ 24 bytes when ASCII-led, ≤ 8 otherwise) that take two or more passes and contain cold pairs. The gain is largest in workload 1, because unchanged cold misses are re-probed on every pass today.
- **Cost.** At most 8 B × 24 = 192 B of per-thread scratch. Nothing changes at build time.
- **Gain bound.** Saved cycles ≤ (cold `step` lookups) × C\_cold + (grid `step` lookups) × C\_grid − (writes) × (one L1 store). The call-site counters give this number before any timing run.
- **Likely regression.** Words that finish in one pass pay the extra stores and get nothing back. More register pressure in the sweep loop could also slow grid-only words, where a lookup is already a single L1/L2 load.
- **Relation to baselines.** On this path it does the thread-local negative cache's job without hashing. It may also move the best multipass/queue cutoff up, so retune the cutoff afterwards as a follow-up.

### 2. Operand-role bits carried in symbols (exact rejection with no hash and no load)

- **Mechanism.** A pair (a, b) can merge only if a is the left operand of some merge and b is the right operand of some merge. `BpeTables::build` already computes `min_rank_left` / `min_rank_right`, and `u32::MAX` there means that role never occurs. Store two role bits per internal id. Reject when `!can_left(a) || !can_right(b)` before hashing. This test is exact for the pairs it rejects: it gives no false negatives, so no fallback is ever needed.
- **What is new compared with the filters already tried.** The two-bit and one-bit filters hash the pair and load a filter word. Role bits need no hash. They also split per operand, so the bits for a merge product can ride in the packed merge value. That makes the reject in `rewrite_neighbours` cost zero memory accesses.
- **Implementation point.** In `tables.rs`, take bits 28–29 of the value's product-id field: shrink `ID_MASK` to 28 bits and assert ids < 2^28. Bit 31 is unused today but only one more bit is needed. Initial symbols read a 2-bit-per-id bitset, about 32 KB at 128K ids, from `convert.rs`. Check it only in the cold branch of `get_value`, since a grid miss is already one load.
- **Extension.** A 16-bit partner signature `left_sig[a]` with bit `(b & 15)` set for each partner b. It is still exact for rejections, costs 2 B per id, and also rejects pairs where both operands are active but never with each other.
- **Conditions.** The share R of cold misses with a role-less operand. This depends on the vocabulary and is unknown. It is likely higher in neighbor rewrites, where the product is often a long token.
- **Cost.** 32 KB, or nothing when carried in the value. Build cost is one pass that already exists.
- **Gain bound.** ≤ R × (cold misses) × (C\_cold\_miss − cost of a bit test).
- **Likely regression.** When R is small, as with byte-level vocabularies where nearly every token extends further, you add a branch per lookup. When R is near 50%, that branch also mispredicts.

### 3. Id-band warm tier (true hits after filtering, skewed access)

- **Mechanism.** Internal ids follow rank order, so pairs whose ids are both small are the early and frequent merges. Route exactly by id: `(a | b) < 512` goes to the grid, `(a | b) < T` (T a power of two) goes to a small warm table, and everything else goes to the cold table. Each pair lives in exactly one table, so nothing is ever probed twice. Size the warm table to stay L2-resident, so frequent cold hits become L2 hits instead of LLC/DRAM hits.
- **Implementation point.** In `tables.rs`, partition `keys` by band before `MphfMap::build` and add one branch in `get_value`. For the prototype, reuse `MphfMap` for the warm table. Switch to the idea-4 format later.
- **Choosing T.** Use the round-1 trace's histogram of cold hits by `max(a, b)` together with the count of merges per band. Pick the largest T whose warm table fits in about 25–50% of L2.
- **Conditions.** Workload 2 with skewed access, where hit traffic concentrates at low ranks. Under uniform access, expect about zero gain.
- **Cost.** Total memory stays about the same: the same entries are split across two tables, with a second small pilot array. Build cost is one more small MPHF.
- **Gain bound.** ≤ H\_warm × (C\_cold\_hit − C\_L2\_hit), where H\_warm counts cold hits that fall in the band. Warm misses also get cheaper. In filtered arms, the filter can be skipped for warm-band pairs, because a warm miss already costs about as much as a filter load.
- **Likely regression.** A band branch that splits traffic close to 50/50 mispredicts. If T is set too high, the warm table spills out of L2 and all that is left is an extra branch.

### 4. Quotiented cache-line table (one dependent load, half-size entries)

- **Mechanism.** Pack the key into K = w\_a + w\_b bits, where the widths come from the largest internal id (K = 36 for ids < 2^18). Apply an invertible mix on K bits, such as multiply by an odd constant mod 2^K followed by an xorshift. Then set bucket = x mod B and tag = x div B. Because the mix is a bijection, (bucket, tag) recovers the full key, so storing only the tag still gives an exact key check. Each entry is 64 bits: tag (≤ 21) + rank (19) + product id (18) + SAFE (1) + spare bits. With 8 entries per 64-B line, a bucket is one line.
- **Lookup.** Mix (a few ALU ops), load one line, compare 8 tags (NEON or unrolled scalar), then unpack to the RC5 value layout. That is one dependent load instead of a pilot load followed by a slot load, and no AHash.
- **Overflow.** Use two-choice placement with the home bucket filled first, and keep a per-bucket overflowed bit in a spare bit. A lookup touches the second line only when the home bucket has overflowed. The build reports what fraction of buckets overflowed.
- **Implementation point.** A new `QuotientMap` in place of `MphfMap` inside `pair_map.rs`, keeping the same `build`/`get`/`iter` API so `merge_list` keeps working. Fall back to `MphfMap` whenever a vocabulary exceeds the 64-bit budget.
- **Cost.** About n\_cold × 8 B / 0.8: around 2.8 MB at 280K, against about 4.6 MB today. Build is a cuckoo-style placement, linear in n in expectation.
- **Gain bound.** Per lookup ≤ (pilot load latency + AHash latency − mix latency), plus fewer LLC/DRAM refills from a footprint about 40% smaller. The second part matters most with several threads sharing the LLC.
- **Likely regression.** Misses in overflowed buckets touch two lines. The 8-way compare costs more instructions than one key compare. The fallback path also means two code paths to maintain.

### 5. Lazy neighbor resolution with rank lower bounds (removes superseded lookups)

- **Mechanism.** In `rewrite_neighbours`, don't look up (L, M) right away. Push a provisional key whose rank is a lower bound: `lb = max(min_rank_left[L], min_rank_right[M])`. If either bound is `u32::MAX`, there is no merge and nothing to push. When the provisional key pops, look the pair up. Drop it if it does not merge, process it if rank == lb, and otherwise re-push the exact key with the same entry index. If the entry is rewritten before then, the lookup is never made.
- **Exactness.** A provisional key never applies a merge. Re-pushed keys keep rank-then-index order, so tie-breaking matches RC5.
- **Implementation point.** `merge_hot_cold_queue.rs`, plus a pending flag in `Entry`. `tables.rs` would keep `min_rank_*` at runtime instead of dropping it: 8 B per id, or 4 B quantized (a rank shifted down is still a valid lower bound).
- **Measure before building.** Instrument the eager RC5 engine. For each neighbor lookup, record whether its entry is rewritten before the key pops and whether lb would have exceeded the rank of the superseding merge. That fraction × the neighbor lookup count is the exact bound, at no risk.
- **Likely regression.** Provisional keys that do resolve to real merges double the heap work, and the lb loads add their own memory traffic.

### Component, not ranked: staged initial lookups

On the queue path, all n − 1 initial pairs are independent. Convert first, then hash every cold pair, prefetch the pilots, then the slots, then resolve. This is group prefetching in the AMAC sense, and PtrHash's own streaming queries do the same. It shares a family with the left/right interleave already tried, so treat it as a component to add on top of idea 4. It is not a separate bet.

## First prototype: pass-carried pair values

Build idea 1 first. It is a diff of about 30 lines, it cannot change results because `get_value` is a pure function, and its gain bound comes from counters alone. Before writing any code, run the RC5 counter build: if multipass `step` lookups are under 10% of cold lookups in every cell, skip to idea 2.

**Hypothesis.** Removing multipass sweep lookups cuts encode cycles in multipass-heavy cells by at least half the bound, where the bound is (removed cold lookups × C\_cold + removed grid lookups × C\_grid). No cell regresses beyond the gate.

### Data structure

`BpeScratch` gets a `pair_values: Vec<u64>`, reserved once to the longest multipass word. Invariant at the start of each pass: `pair_values[i] == tables.get_value(&symbols[i], &symbols[i + 1])` for every `i < len - 1`.

### Lookup steps

1. `convert_multipass` pushes every looked-up value into `pair_values` and still returns the minimum. There are no extra lookups.
2. `MergeState::step` reads `pair_values[read_cursor]` instead of calling `get_value`, and no longer needs to load the right symbol.
3. `MergeState::write` keeps its existing rule: reuse the carried value after a copy, or look up after a merge. It then also stores the result into `pair_values[write_cursor - 1]`. Writes land below the read cursor, so the in-place update never overwrites a value the sweep has yet to read.

```rust
// merge_multipass.rs, the only two changed lines in the hot loop
let pair_value = values[self.read_cursor];                 // was: tables.get_value(&left, &right)
...
let v = cached.unwrap_or_else(|| tables.get_value(&symbols[w - 1], &symbol));
values[w - 1] = v;                                        // new: carried to the next pass
self.next_merge = cmp::min(self.next_merge, v);
```

### Fallback conditions

None are needed for correctness. A `verify-carry` cargo feature adds `debug_assert_eq!(values[r], tables.get_value(..))` at every read, and the whole correctness suite runs with it on once. If short one-pass words regress, gate the stores on `len >= 4`; conversion still fills the array.

### Applies to

Words routed to multipass in both workloads, at any skew. Expect the largest effect in workload 1, where cold misses are re-probed every pass, and in uniform access, where those misses leave L2.

### Measurements

| Measure | Tool | Supports the hypothesis | Falsifies it |
| --- | --- | --- | --- |
| Lookups by call site × outcome | `lookup-stats` feature, thread-local counters, never in timed builds | `step` lookups = 0; conversion and write counts unchanged | Any other count moves, which points to a logic change |
| CPU cycles per input byte | `perf stat -e cpu_cycles` | Drop ≥ 50% of the counter-derived bound | Drop < 20% of the bound: the removed lookups were already hidden by out-of-order overlap |
| Retired instructions | `inst_retired` | Drop ≈ removed lookups × instructions per lookup (taken from the microbenchmark) | Rises, meaning the store and spill cost outweighs the saving |
| Branch mispredicts | `br_mis_pred_retired` | Flat | Rises > 5% |
| Data-cache refills | `l1d_cache_refill`, `l2d_cache_refill`, `ll_cache_miss_rd` | L2/LLC refills drop in proportion to the removed cold lookups | Flat L2 refills: those lookups were L2 hits, so the lower bound on gain applies |
| Memory stall share | `stall_backend_mem` / `cpu_cycles` | Falls | Unchanged, with the cycle drop explained by instruction count alone |

Event names follow the Arm architected PMU events. Check them with `perf list` on the target part, since availability varies between Neoverse generations.

If the result is falsified because out-of-order overlap was hiding the lookups, multipass was not latency-bound. Move effort to ideas 3 and 4, which shorten the latency the queue path is waiting on.

## Reproducible A/B

The A/B is one harness comparing two binaries: public RC5 at `1915b16c` and the candidate. Both use the same seeds and run on the same host, interleaved ABBA. Every result records the generator version, seeds, binary hashes, rustc version, codegen flags (`target-cpu`, LTO, codegen-units) and kernel.

### Synthetic vocabulary (fixed seed)

1. **Lexicon.** 200K pseudo-words from a fixed-seed byte-level Markov chain: mostly ASCII, about 10% multi-byte UTF-8, word frequencies Zipf with s = 1.1.
2. **Merges.** Train byte-level BPE with the library's own trainer on a corpus sampled from the lexicon. Produce four sizes: 200 merges (all in the grid, so the cold table is the lone slot), 5K, 50K and 280K (llama-3 scale, cold table larger than L2).
3. **Converted-vocabulary features.** Add alternate-split merges for about half the products, giving duplicate products like llama-3's 280K merges onto 128K products. Then swap about 5% of adjacent ranks so that roughly 20% of merges come out unsafe. Log the measured duplicate and unsafe shares.
4. **Edge models.** No merges; one merge; exactly one cold merge at the 511/512 boundary; an affixed model (`continuing_subword_prefix` + `end_of_word_suffix`); a char-level model with `byte_fallback`; and one with `unk` + `fuse_unk`.

### Synthetic inputs and matrix

- **Workload 1, mostly misses.** Text from a second Markov chain with a different seed, mixed with random identifiers, hex and base64. Counters must show ≥ 80% of cold lookups missing.
- **Workload 2, hits matter after the filter.** In-lexicon text, run with the two-bit filter on. Counters × microbenchmark costs must show true hits ≥ 50% of the remaining cold-lookup cost.
- **Skew.** Zipf s = 1.1 over lexicon words, or uniform over the lexicon.
- **Request size.** Short is 256 B (about 50 words); long is 256 KB.
- **Threads.** 1, and N = all physical cores of one socket.
- **Word cache.** Off in the main matrix so lookup cost is isolated. One extra row with the default cache shows what users would see.

That makes 2 workloads × 2 skews × 2 sizes × 2 thread counts = 16 cells, run on the 50K and 280K vocabularies (32 cells). The arms are RC5 and the candidate. For any idea that depends on a filter (2, 3, or anything combined with one), add RC5 + filter and candidate + filter. The decision compares like with like: candidate + filter against RC5 + filter.

End-to-end metrics: per-request latency P50 and P95 (P99 for information), from ≥ 20K requests per block for short requests and ≥ 500 for long. Multi-thread cells also report tokens/s.

### Cold-table microbenchmark

- **Key streams.** (a) Per-call-site traces replayed from the end-to-end runs. (b) Synthetic streams with hit share 0, 0.05, 0.3, 0.7 and 1, under Zipf and uniform key choice. Misses are near-misses (a member with one id ±1, or with a and b swapped) mixed with random keys.
- **Modes.** Throughput mode uses independent keys. Latency mode makes the next key depend on the previous result, which exposes the length of the dependent chain.
- **Conditions.** Medium and large tables. Run alone, and with a co-runner streaming through the LLC on the other cores.
- **Output.** Cycles, instructions and refills per lookup, split into hit and miss, read with `perf_event_open` around fixed-size batches. These per-lookup costs are the C\_cold values used in every gain bound above.

### Correctness (hard gate: zero differences)

- **Differential output.** Token ids and offsets byte-identical to RC5 across every workload input plus a fixed-seed fuzz corpus of 10M strings.
- **Targeted cases.** Empty input; a single character. Word lengths at gate − 1, gate and gate + 1 for both gates (8 and 24), including a multi-byte character straddling the gate. Delimiter-only words (space, `Ġ`, `▁`) and delimiter + content. Runs of one repeated byte, length 2–40, to exercise equal ranks and leftmost-first order. Equal-rank keys split between the cold vector and the hot heap. Unsafe merges where batching would change the result. Ids at 511/512 and at the warm-band edge T − 1/T.
- **Table equivalence (ideas 2–4).** For every merge key, new `get` equals old `get`. 10M random non-members and adversarial near-misses return `u64::MAX`. `merge_list()` and `prove_fold()` are identical.
- **Failures.** Minimize any failing input automatically and add it to the regression suite.

### Regression gate (fixed before the run)

| Check | Threshold |
| --- | --- |
| Token ids and offsets | Zero differences |
| P50 latency ratio, every cell | Upper 95% CI bound ≤ 1.01 |
| P95 latency ratio, every cell | Upper 95% CI bound ≤ 1.02 |
| Microbenchmark cycles per lookup, each hit/miss class | Upper 95% CI bound ≤ 1.02 |
| Win | At least one target cell with upper bound ≤ 0.97, and the median ratio across all cells ≤ 1.00 |
| Memory | At most +1 MB or +5% per model, whichever is larger |
| Build time | At most +10% |

### Noise protocol

- **Setup.** Pin threads and isolate cores (`isolcpus`, `nohz_full`) where the host allows. Record the frequency policy and the transparent huge page (THP) setting. Discard warm-up: the first 10% of requests in each block.
- **Blocks.** At least 10 ABBA blocks per cell, each one a fresh process so layout and ASLR vary. Compute paired per-block ratios of P50 and P95, with a bootstrap 95% CI (10K resamples).
- **If noise is high,** meaning the coefficient of variation of block medians is > 2% or the CI is wider than the 3% win threshold:
  1. Double the number of blocks, to 20 and then 40.
  2. Compare instruction and cycle ratios. If instructions are stable and cycles are noisy, the noise is environmental: move to a dedicated host.
  3. Rebuild both arms with a different function alignment (`-C llvm-args=-align-all-functions=6`) and link order. If the sign of the effect flips, report it as not distinguishable from layout effects.
  4. Repeat on a second host of the same type. Accept only if both hosts pass the gate.

## Sources

- [huggingface/tokenizers](https://github.com/huggingface/tokenizers), v1.0.0-rc.5, commit 1915b16c31697df364a757bfddb6841012e8f4eb (the excerpts in the brief).
- Groot Koerkamp, [PtrHash: Minimal Perfect Hashing at RAM Throughput](https://arxiv.org/abs/2502.15539), SEA 2025, with [source code](https://github.com/RagnarGrootKoerkamp/ptrhash). Covers the pilot-then-slot query and streaming queries with prefetch.
- [ptr\_hash crate docs](https://docs.rs/crate/ptr_hash/2.1.1), for space per key of `FastPtrHash`.
- [aHash](https://github.com/tkaitchuck/aHash) and its [lib.rs](https://codebrowser.dev/slint/crates/ahash/src/lib.rs.html), for when the AES path versus the fallback hasher is compiled in.
- Kocberber, Falsafi, Grot, [Asynchronous Memory Access Chaining](https://infoscience.epfl.ch/record/220654), PVLDB 9(4), 2015. The group-prefetching component.


---

# Follow-up experiments after cold-table filtering

## Baseline and priority

Use the RC5 build with blocked two-bit filtering and splitmix64 as the performance control. Profile and collect exactness evidence before changing Rust. Prioritize doing less BPE work per byte on long Han-heavy inputs.

The filter skipped 73.94% of cold-table queries and improved single-core encoding by about 6%. Dividing the latency gain by the query reduction assumes similar per-query costs and negligible filter overhead. Treat that calculation as a rough estimate. Earlier results also motivate checking branch and memory costs separately. Failed branch-heavy prototypes alone cannot establish which cost dominated.

## Stage 1 | Run these two experiments first

### 1. Screen provably safe cuts within Han spans in Python

- Obtain the spans the current Qwen tokenizer actually sends to BPE, after normalization and pre-tokenization. Count eligible Han boundaries, queue volume, and how often whole spans already use a shortcut or hit the word cache.
- For the specific model, verify that the active merge products concatenate their operands' underlying bytes. Build an exact set of adjacent Han characters found in those product bytes. A conservative vocabulary scan is also valid if it covers every active merge product in the same byte representation. Decode byte-level vocabulary spellings correctly and include converted alternatives. A raw scan of serialized vocabulary text may omit necessary pairs.
- Consider a boundary only when both adjacent characters become one initial symbol each and the model has no positional affixes. Under those conditions, the first merge crossing the cut must produce a token containing the two characters across that boundary. Absence from the exact set proves that such a merge cannot occur. A later Bloom filter may conservatively retain extra boundaries. It must preserve every indexed pair.
- Report cut coverage, piece-length percentiles, estimated queue-to-multipass migration, and a cache replay for whole spans versus pieces at equal capacity. Weight opportunities by the BPE work they can avoid and include the per-boundary screening cost in any prototype decision. Treat the expected one-to-four-character pieces as an empirical question.
- Compare original whole-span BPE IDs with concatenated piece IDs. Use the same BPE stage for both arms. Reentering the full pipeline separately for each piece can change normalization, pre-tokenization, or boundary handling. Include leading delimiters, mixed Han/ASCII, punctuation, rare Han, and folded versus byte fallback cases.
- Proceed to a Rust prototype if the measurements show meaningful coverage of actual queue work and exact parity. Make the split decision after existing whole-span shortcuts miss, so hot whole-span cache hits keep their current path.

### 2. Attribute BPE cycles and branch misses on the current build

- Run guarded 1- and 8-core captures over the same long requests, plus short ASCII and mixed cases. Compare queue and multipass within the encoding region. Use PMU events supported by the target for cycles, instructions, branch misses, and data-cache refills. Attribute them to the two paths with sampling or separate region measurements. Keep instrumentation out of timed builds.
- Report top-down bad-speculation metrics where available on the PMU. Use path-specific branch measurements when direct top-down metrics are unavailable. A process-wide branch count alone does not identify the costly merge branch.
- Previous long-input diagnostics found that multipass sweep cold queries were only 0.575% of all cold queries. The carry prototype benefited targeted short ASCII inputs. Measure the post-cut workload before extending that result to long Han spans.

## Stage 2 | Prototype only where Stage 1 finds a measurable opportunity

| Direction | First measurement or correctness condition |
|---|---|
| Mask-based multipass | Start from carried pair values. Generate a match mask, select the original leftmost non-overlapping matches, and preserve the one-merge behavior for unsafe ranks. Validate overlapping adjacent matches and rank ties against the scalar engine before timing. Pick compaction and vector-min operations that the target supports. Proceed when multipass branch cost is material in the intended workload. |
| Read-only shared word cache | Replay real word traces for the 1- and 8-shard mappings. Compare equal total capacity and byte budgets across thread-local, shared, and shared-plus-local variants. Measure warm-up and hot lookup costs, including contention or publication overhead. Bind entries to the same model and encoding policy and use the existing exact key semantics. Compare whole spans and eligible cut pieces as separate cases. |
| Huge pages for cold data | Start with a read-only page-size and PMU check. Earlier 8-core profiling measured 0.043 DTLB walks per thousand instructions. Recheck the current build before treating walks as a bottleneck. If the data warrants a test, use process-scoped allocation, verify the actual backing page size, and record memory, page faults, and tails. The previous 6.65 MiB peak RSS increase covered the entire process. Separate resident allocation from layout effects before attributing it to the cold table. |
| Vectorize multipass across short words | Consider this after short-word multipass is a material share of the remaining cycles. Measure lane utilization, gather cost, and the effect of words finishing at different times before expanding the implementation. |

## A/B acceptance gates

- Use the same RC5 control and build settings, exact output ID parity, and the same span boundaries where an experiment does not change them. Check exposed Encoding fields and any offsets available in lower-level instrumentation. Cover the existing long requests, short ASCII, and mixed inputs.
- Run paired 1- and 8-core comparisons with interleaved order and repeat an independent run if tail estimates are inconclusive. Compare P50, P95, cycles per token, and peak RSS. Require no measured P50 or P95 regression on the protected matrix before adopting a candidate. A confidence interval that still allows a regression calls for a repeat or an inconclusive result.
- Build on the designated build host. On the protected ARM host, retain the existing CinderX guard, idle priority, affinity, memory limit, and timeout. Use the same production-facing entry point for both timed arms.
