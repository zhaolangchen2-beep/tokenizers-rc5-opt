use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::parallelism::pool;
use crate::pipeline::scratch_pool::{EncodeScratch, ScratchGuard};
use crate::pipeline::{
    EncodeHandle, EncodeOptions, Encoding, Input, Inputs, Model, PreTokens, Segment,
    SpecialSegmentIterator, Token, Tokenize, Tokenizer,
};

/// Which half of an [`Input::Pair`] a chunk was cut from. [`Input::Single`] is all `A`.
///
/// Local to the planner: the post-processor used to spell its sequences this way, but a
/// `Template` now carries the two type ids positionally and has no need of the distinction.
#[derive(Clone, Copy, Debug)]
enum Seq {
    A,
    B,
}

use super::Result;

/// Threshold below which [`Inputs`] are encoded serially on the caller thread
// `pub` (re-exported by `pipeline`): the differential "parallel == serial" tests live in
// `tk-convert` now — they need a `Tokenizer` to build from — and have to size an input past
// this threshold to reach the parallel path at all.
pub const PARALLEL_MIN_BYTES: usize = 8 * 1024;

const BPE_SHARD_MIN_BYTES: usize = 256 * 1024;
const BPE_SHARD_MIN_SPANS: usize = 8_192;
const BPE_SHARD_TARGET_BYTES: usize = 48 * 1024;

/// Cut just before an unambiguous punctuation boundary in the Qwen grammar.
/// A preceding Han letter cannot consume the punctuation, and the punctuation
/// stays with its entire following context, including any letter it prefixes.
fn qwen_cut(text: &str, target: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    for split in target.max(3)..target.saturating_add(1024).min(bytes.len().saturating_sub(2)) {
        if matches!(&bytes[split..split + 3], b"\xe3\x80\x82" | b"\xe3\x80\x81" | b"\xef\xbc\x8c")
            && text.is_char_boundary(split - 3)
            && text[split - 3..split]
                .chars()
                .next()
                .is_some_and(|ch| ('\u{4e00}'..='\u{9fff}').contains(&ch))
        {
            return Some(split);
        }
    }
    None
}

pub(super) fn tokenize_qwen_chunks(
    tokenizer: &Tokenizer,
    text: &str,
    pool: &rayon::ThreadPool,
    output: &mut Vec<Token>,
    normalize: bool,
) -> Result<bool> {
    use crate::pipeline::PreTokenizer;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    if text.len() < BPE_SHARD_MIN_BYTES
        || text.len() > u32::MAX as usize
        || !*ENABLED.get_or_init(|| std::env::var("HF_PAR_EARLY_SPLIT").as_deref() == Ok("1"))
    {
        return Ok(false);
    }
    let pre_tokenizer = &tokenizer.inner.pre_tokenizer;
    let only = match pre_tokenizer {
        PreTokenizer::Sequence(seq) => {
            let mut children = seq
                .pre_tokenizers()
                .iter()
                .filter(|p| !matches!(p, PreTokenizer::None));
            match (children.next(), children.next()) {
                (Some(child), None) => child,
                _ => return Ok(false),
            }
        }
        other => other,
    };
    if !matches!(only, PreTokenizer::Split(split) if split.is_cl100k_isolated()) {
        return Ok(false);
    }
    static SHARD_BYTES: OnceLock<usize> = OnceLock::new();
    let shard_bytes = *SHARD_BYTES.get_or_init(|| {
        std::env::var("HF_BENCH_QWEN_KIB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&kib| (16..=192).contains(&kib))
            .unwrap_or(48) * 1024
    });
    static SHARD_COUNT: OnceLock<Option<usize>> = OnceLock::new();
    let parts = SHARD_COUNT
        .get_or_init(|| {
            std::env::var("HF_BENCH_QWEN_COUNT").ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&count| (16..=384).contains(&count))
        })
        .unwrap_or_else(|| (pool.current_num_threads() * 3).min(text.len().div_ceil(shard_bytes)));
    let mut chunks = Vec::with_capacity(parts);
    let mut start = 0;
    for part in 1..parts {
        let target = ((text.len() as u64 * part as u64 / parts as u64) as usize).max(start + 1);
        if let Some(end) = qwen_cut(text, target)
            && end > start
        {
            chunks.push(&text[start..end]);
            start = end;
        }
    }
    if chunks.len() + 1 < parts.div_ceil(2) || chunks.is_empty() {
        return Ok(false);
    }
    chunks.push(&text[start..]);
    let process = |chunk: &str| -> Result<Vec<Token>> {
                let mut scratch = tokenizer.get_scratch();
                let EncodeScratch {
                    model,
                    pre_tokens,
                    split,
                } = &mut *scratch;
                // Each right chunk begins with NFC-stable punctuation that cannot
                // compose with the preceding Han letter.
                let chunk: std::borrow::Cow<'_, str> = if normalize {
                    super::normalize_all(&tokenizer.inner.normalizers, chunk, 0)?
                } else {
                    std::borrow::Cow::Borrowed(chunk)
                };
                let pre_tokens = pre_tokenizer.pre_tokens(&chunk, split, pre_tokens)?;
                let mut tokens = Vec::with_capacity(chunk.len() / 3);
                tokenizer
                    .inner
                    .model
                    .tokenize_spans(pre_tokens, model, &mut tokens)?;
                Ok(tokens)
    };
    // Only a caller outside this pool may block on its workers.
    if pool.current_thread_index().is_none() && std::env::var_os("NO_OVERLAP").is_none() {
        use std::sync::atomic::{AtomicUsize,Ordering};
        let next=AtomicUsize::new(0);
        let n=chunks.len();
        let workers=pool.current_num_threads().min(n);
        let mut pending: Vec<Option<Result<Vec<Token>>>>=(0..n).map(|_|None).collect();
        let (tx,rx)=std::sync::mpsc::channel();
        return pool.in_place_scope(|scope| {
            for _ in 0..workers {
                let (tx,work,inputs,index)=(tx.clone(),&process,&chunks,&next);
                scope.spawn(move |_| loop {
                    let idx=index.fetch_add(1,Ordering::Relaxed);
                    let Some(&part)=inputs.get(idx) else {break;};
                    if tx.send((idx,work(part))).is_err(){break;}
                });
            }
            drop(tx);
            output.reserve(text.len()/2);
            let mut ready=0;
            while let Ok((idx,result))=rx.recv() {
                pending[idx]=Some(result);
                while ready<n {
                    let Some(shard)=pending[ready].take() else {break;};
                    output.extend(shard?);
                    ready+=1;
                }
            }
            if ready!=n {return Err("incomplete parallel encoding".into());}
            Ok(true)
        });
    }
    let shards = pool.install(|| chunks.into_par_iter().map(process).collect::<Vec<_>>());
    let shards = shards.into_iter().collect::<Result<Vec<_>>>()?;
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
    Ok(true)
}

#[test]
fn qwen_cut_preserves_pretokenization() {
    fn spans(text: &str, offset: u32, cl100k: bool) -> Vec<(u32, u32)> {
        let mut tags = vec![0; text.len()];
        bitcannon::classify::classify(text.as_bytes(), &mut tags);
        let mut starts = vec![0; text.len().div_ceil(64)];
        let mut output = vec![bitcannon::Span::default(); text.len()];
        let count = if cl100k {
            bitcannon::bitcannon_cl100k(text.as_bytes(), &tags, &mut starts, &mut [], &mut output)
        } else {
            bitcannon::bitcannon_qwen(text.as_bytes(), &tags, &mut starts, &mut [], &mut output)
        };
        output[..count].iter().map(|span| (offset + span.start, offset + span.end)).collect()
    }

    for padding in 0..64 {
        for middle in ["甲。乙", "甲、！\r\n", "甲，345", "甲。e\u{301}", "甲。\r\n 乙"] {
            let text = format!("{}’s{middle}，春。秋\n\t", "a".repeat(padding));
            let cut = qwen_cut(&text, padding).unwrap();
            let (left, right) = text.split_at(cut);
            for cl100k in [false, true] {
                let mut joined = spans(left, 0, cl100k);
                joined.extend(spans(right, cut as u32, cl100k));
                assert_eq!(joined, spans(&text, 0, cl100k), "cl100k={cl100k} {text:?}");
            }
        }
    }
    assert_eq!(qwen_cut("a。乙", 0), None);
}

#[cfg(all(test, feature = "normalizers"))]
#[test]
fn qwen_cut_preserves_nfc_across_chunks() {
    use unicode_normalization::UnicodeNormalization;

    for punctuation in ['。', '、', '，'] {
        let text = format!("e\u{301}가甲{punctuation}\u{301}가e\u{301}");
        let split = qwen_cut(&text, 0).unwrap();
        let (left, right) = text.split_at(split);
        assert_eq!(left.nfc().chain(right.nfc()).collect::<String>(), text.nfc().collect::<String>());
    }
}

pub(super) fn tokenize_bpe_shards(
    tokenizer: &Tokenizer,
    pre_tokens: PreTokens<'_>,
    pool: &rayon::ThreadPool,
    output: &mut Vec<Token>,
) -> Result<bool> {
    let bytes = pre_tokens.chunk().len();
    let spans = pre_tokens.spans();
    if bytes < BPE_SHARD_MIN_BYTES || spans.len() < BPE_SHARD_MIN_SPANS {
        return Ok(false);
    }
    let parts = (pool.current_num_threads() * 4).min(bytes.div_ceil(BPE_SHARD_TARGET_BYTES));
    let mut ranges = Vec::with_capacity(parts);
    let mut start = 0;
    for part in 1..parts {
        let target = (bytes as u64 * part as u64 / parts as u64) as usize;
        // Cut only the existing span list and leave each span entirely intact.
        let end = spans.partition_point(|span| (span.start as usize) < target);
        if start < end && end < spans.len() {
            ranges.push(start..end);
            start = end;
        }
    }
    if ranges.is_empty() {
        return Ok(false);
    }
    ranges.push(start..spans.len());

    static TRACE: OnceLock<bool> = OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var("HF_PAR_BPE_TRACE").as_deref() == Ok("1")) {
        eprintln!(
            "PAR_BPE {bytes} {} {} {}",
            spans.len(),
            pool.current_num_threads(),
            ranges.len()
        );
    }

    // Indexed Rayon collection preserves the logical order. Each shard has its
    // own model scratch and the original text and byte offsets.
    let shards: Result<Vec<Vec<Token>>> = pool.install(|| {
        ranges
            .into_par_iter()
            .map(|range| {
                let mut scratch = tokenizer.get_scratch();
                let shard = pre_tokens.subrange(range);
                let mut tokens = Vec::with_capacity(shard.spans().len());
                tokenizer
                    .inner
                    .model
                    .tokenize_spans(shard, &mut scratch.model, &mut tokens)?;
                Ok(tokens)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    });
    let shards = shards?;
    output.reserve(shards.iter().map(Vec::len).sum());
    for shard in shards {
        output.extend(shard);
    }
    Ok(true)
}

impl Input {
    fn len(&self) -> usize {
        match self {
            Self::Single(s) => s.len(),
            Self::Pair(s1, s2) => s1.len() + s2.len(),
        }
    }
}

impl Inputs {
    fn size_bytes(&self) -> usize {
        self.as_slice().iter().map(Input::len).sum()
    }

    fn get(&self, i: usize) -> Option<&Input> {
        self.as_slice().get(i)
    }
}

/// TODO: benchmark with and without to validate usefulness
/// Isolate an atomic in its own cache line to avoid excessive invalidation when multiple threads
/// access the value
#[repr(align(64))]
struct CachePadded<T>(pub(crate) T);

struct Slot<T>(UnsafeCell<Option<T>>);

impl<T> Slot<T> {
    fn new(value: Option<T>) -> Self {
        Self(UnsafeCell::new(value))
    }

    unsafe fn set(&self, value: T) {
        unsafe { *self.0.get() = Some(value) };
    }

    // TODO: safety doc
    fn take(&self) -> Option<T> {
        unsafe { &mut *self.0.get() }.take()
    }
}

type ChunkResult = Slot<Result<Vec<Token>>>;
/// SAFETY: we make sure each chunk's result is set by only one given thread thanks to
/// [`EncodeBatch::next_task`]
unsafe impl Sync for ChunkResult {}

type EncodingResult = Slot<Result<Encoding>>;
/// SAFETY: we make sure each result is set only by one thread thanks to [`EncodeBatch::remaining`]
unsafe impl Sync for EncodingResult {}

struct SequenceChunk {
    /// Sequence index in the [`Inputs`] batch
    seq: usize,
    /// The chunk's index within a sequence, because a given sequence can be split into multiple chunks for better parallelism
    idx: usize,
    /// Which member of the input pair ([`Seq::A`] for [`Input::Single`])
    side: Seq,
    /// The range within the input sequence to encode
    range: Range<usize>,
}

struct Plan {
    /// Sequence chunks created based on the inputs
    chunks: Vec<SequenceChunk>,
    /// Groups of sequence chunks to be picked up by workers: this is used so that a given worker can process
    /// a given number of bytes in one go rather than contend on [`EncodeBatch`] (useful when lots of tiny chunks)
    tasks: Vec<Range<usize>>,
    /// Contains the per-sequence length of [`Seq::A`] of a pair of inputs ([`Input::Single`] is
    /// always considered [`Seq::A`])
    side_a_len: Vec<usize>,
    /// Empty pre-allocated output buffer
    outputs: Vec<Vec<ChunkResult>>,
    /// Number of chunks per sequence (accessed via `chunk_count[seq]`)
    chunk_count: Vec<usize>,
}

struct EncodeBatch {
    inputs: Box<Inputs>,
    chunks: Vec<SequenceChunk>,
    /// All the tasks to be picked up by workers: each tasks represents one or many [`SequenceChunk`]s to process
    tasks: Vec<Range<usize>>,
    outputs: Vec<Vec<ChunkResult>>,
    encodings: Vec<EncodingResult>,
    /// Chunks left to encode per sequence (remaining[seq] == chunks_left)
    remaining: Vec<AtomicUsize>,
    cancelled: AtomicBool,
    /// Cursor for threads to pick up the next task (group of sequence chunks) to work on
    next_task: CachePadded<AtomicUsize>,
    tokenizer: Tokenizer,
    span_pool: Option<Arc<rayon::ThreadPool>>,
    options: EncodeOptions,
    /// Completion queue containing the list of chunks (inserted as their sequence idx) that have finished, in completion order
    /// This enables us to track the number of remaining chunks, to know when we can return a result
    completion_queue: Vec<AtomicUsize>,
    /// Cursor that each thread increments to add a completed chunk to the completion queue
    next_completed: CachePadded<AtomicUsize>,
    side_a_len: Vec<usize>,
}

impl EncodeBatch {
    const NOT_DONE: usize = usize::MAX;

    fn len(&self) -> usize {
        self.outputs.len()
    }

    /// Sequence index published at completion slot `i`, or `None` if no chunk has finished
    fn completed_seq(&self, i: usize) -> Option<usize> {
        match self.completion_queue[i].load(Ordering::Acquire) {
            Self::NOT_DONE => None,
            seq => Some(seq),
        }
    }

    fn encode_task(&self, scratch: &mut EncodeScratch) -> bool {
        if self.cancelled.load(Ordering::Relaxed)
            || self.next_task.0.load(Ordering::Relaxed) >= self.tasks.len()
        {
            return false;
        }
        let t = self.next_task.0.fetch_add(1, Ordering::Relaxed);
        let Some(task) = self.tasks.get(t) else {
            return false;
        };

        let mut finished = Vec::new();
        for i in task.clone() {
            let chunk = &self.chunks[i];
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let input = self
                    .inputs
                    .get(chunk.seq)
                    .ok_or_else(|| format!("invalid chunk index: {}", chunk.seq))?;
                let input = match input {
                    Input::Single(s) => s,
                    Input::Pair(s1, s2) => match chunk.side {
                        Seq::A => s1,
                        Seq::B => s2,
                    },
                };
                self.tokenizer.encode_sequence_with(
                    &input[chunk.range.clone()],
                    chunk.range.start,
                    &self.options,
                    scratch,
                    self.span_pool.as_deref(),
                )
            }))
            .unwrap_or_else(|_| Err("encode worker panicked".into()));
            // SAFETY: no two threads can share the same chunk because each chunk is owned by
            // only one task
            unsafe { self.outputs[chunk.seq][chunk.idx].set(res) };

            if self.remaining[chunk.seq].fetch_sub(1, Ordering::AcqRel) == 1 {
                let encoding = self.reconstruct(chunk.seq);
                // SAFETY: only the thread that decremented self.remaining[chunk.seq] to 0 writes to
                // the slot
                unsafe { self.encodings[chunk.seq].set(encoding) };
                finished.push(chunk.seq);
            }
        }

        if !finished.is_empty() {
            let base = self
                .next_completed
                .0
                .fetch_add(finished.len(), Ordering::Relaxed);
            for (i, seq) in finished.into_iter().enumerate() {
                self.completion_queue[base + i].store(seq, Ordering::Release);
            }
        }

        true
    }

    fn reconstruct(&self, seq: usize) -> Result<Encoding> {
        let chunk_results = &self.outputs[seq];
        let a_len = self.side_a_len[seq];
        let a = drain(&chunk_results[..a_len])?;
        let b = (a_len < chunk_results.len())
            .then(|| drain(&chunk_results[a_len..]))
            .transpose()?;
        self.tokenizer.post_process(a, b, &self.options)
    }

    fn take_encoding(&self, seq: usize) -> Result<Encoding> {
        self.encodings[seq]
            .take()
            .expect("[BUG] completion signalled before the encoding was published")
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

pub(crate) struct StreamingIter {
    batch: Arc<EncodeBatch>,
    next: usize,
    completed: usize,
}

impl StreamingIter {
    fn new(batch: Arc<EncodeBatch>) -> Self {
        Self {
            batch,
            next: 0,
            completed: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.batch.len()
    }
}

impl Iterator for StreamingIter {
    type Item = (usize, Result<Encoding>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.completed == self.batch.len() {
            return None;
        }
        let mut scratch = None;
        loop {
            if let Some(seq) = self.batch.completed_seq(self.next) {
                self.next += 1;
                self.completed += 1;
                return Some((seq, self.batch.take_encoding(seq)));
            }
            let scratch = scratch.get_or_insert_with(|| self.batch.tokenizer.get_scratch());
            // The caller has to wait for results regardless: instead of parking or empty
            // spinning, we do useful work
            if !self.batch.encode_task(scratch) {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for StreamingIter {
    fn drop(&mut self) {
        self.batch.cancel();
    }
}

fn drain(results: &[ChunkResult]) -> Result<Vec<Token>> {
    if let [only] = results {
        return only
            .take()
            .expect("[BUG] failed to take the chunk's result when we expect it to be present");
    }
    let mut out = Vec::with_capacity(results.len());
    for res in results {
        match res.take() {
            Some(Ok(tokens)) => out.push(tokens),
            Some(Err(e)) => return Err(e),
            None => {
                unreachable!(
                    "[BUG] failed to take the chunk's result when we expect it to be present"
                )
            }
        }
    }
    Ok(out.concat())
}

impl Tokenizer {
    fn get_scratch(&self) -> ScratchGuard<'_> {
        self.inner.scratch_pool.get(&self.inner.model)
    }

    fn plan_sequence(
        &self,
        seq_idx: usize,
        side: Seq,
        input: &str,
        encode_special_tokens: bool,
        chunks: &mut Vec<SequenceChunk>,
        seq_outputs: &mut Vec<ChunkResult>,
    ) {
        // If input is not at least twice the size of the minimum meaningful parallel
        // chunk's size, we emit the full input as its own chunk because splitting would be inefficient
        if input.len() < 2 * PARALLEL_MIN_BYTES {
            chunks.push(SequenceChunk {
                seq: seq_idx,
                idx: seq_outputs.len(),
                side,
                range: 0..input.len(),
            });
            seq_outputs.push(ChunkResult::new(None));
            return;
        }
        let current_chunks_len = chunks.len();
        for segment in SpecialSegmentIterator::new(
            input,
            &self.inner.added_vocabulary,
            false,
            encode_special_tokens,
        ) {
            let idx = seq_outputs.len();
            let (segment, offset) = match segment {
                Segment::SpecialToken(id) => {
                    let token = Token::from(id);
                    seq_outputs.push(ChunkResult::new(Some(Ok(vec![token]))));
                    continue;
                }
                Segment::Text { text, input_offset } => (text, input_offset),
            };
            chunks.push(SequenceChunk {
                seq: seq_idx,
                idx,
                side,
                range: offset..offset + segment.len(),
            });
            seq_outputs.push(ChunkResult::new(None));
        }
        // make sure we have at least one chunk per sequence, otherwise we'll wait indefinitely
        // for a completion event
        if current_chunks_len == chunks.len() {
            let idx = seq_outputs.len();
            // sentinel chunk resulting in an encode no-op since range is 0..0
            chunks.push(SequenceChunk {
                seq: seq_idx,
                idx,
                side,
                range: 0..0,
            });
            seq_outputs.push(ChunkResult::new(None));
        }
    }

    fn plan_work(&self, inputs: &Inputs, options: &EncodeOptions) -> Plan {
        let mut chunks = Vec::with_capacity(inputs.len());
        let mut side_a_len = Vec::with_capacity(inputs.len());
        let mut outputs = Vec::with_capacity(inputs.len());
        for (seq_idx, input) in inputs.into_iter().enumerate() {
            let mut seq_outputs = vec![];
            match input {
                Input::Single(s) => {
                    self.plan_sequence(
                        seq_idx,
                        Seq::A,
                        s,
                        options.encode_special_tokens,
                        &mut chunks,
                        &mut seq_outputs,
                    );
                    side_a_len.push(seq_outputs.len());
                }
                Input::Pair(s1, s2) => {
                    self.plan_sequence(
                        seq_idx,
                        Seq::A,
                        s1,
                        options.encode_special_tokens,
                        &mut chunks,
                        &mut seq_outputs,
                    );
                    let a_len = seq_outputs.len();
                    self.plan_sequence(
                        seq_idx,
                        Seq::B,
                        s2,
                        options.encode_special_tokens,
                        &mut chunks,
                        &mut seq_outputs,
                    );
                    side_a_len.push(a_len);
                }
            }
            outputs.push(seq_outputs);
        }
        // make sure larger chunks are first in the batch to avoid having a straggler at the end
        let mut boundary = 0;
        for i in 0..chunks.len() {
            if chunks[i].range.len() >= PARALLEL_MIN_BYTES {
                chunks.swap(boundary, i);
                boundary += 1;
            }
        }
        let chunk_count = chunks.iter().fold(vec![0; outputs.len()], |mut uc, u| {
            uc[u.seq] += 1;
            uc
        });
        let mut tasks = Vec::new();
        let mut start = 0;
        let mut acc = 0;

        for (i, u) in chunks.iter().enumerate() {
            acc += u.range.len();
            if acc >= PARALLEL_MIN_BYTES {
                tasks.push(start..i + 1);
                start = i + 1;
                acc = 0;
            }
        }

        if start < chunks.len() {
            tasks.push(start..chunks.len());
        }

        Plan {
            chunks,
            tasks,
            side_a_len,
            outputs,
            chunk_count,
        }
    }
}

pub(crate) fn encode(tok: &Tokenizer, inputs: Inputs, options: &EncodeOptions) -> EncodeHandle {
    if inputs.size_bytes() < PARALLEL_MIN_BYTES {
        return EncodeHandle::blocking(
            tok.encode_serial(inputs, options),
            tok.resolve_padding(&options.padding).cloned(),
        );
    }
    if let Inputs::Single(Input::Single(seq)) = &inputs
        && seq.len() < 2 * PARALLEL_MIN_BYTES
    {
        return EncodeHandle::blocking(
            tok.encode_serial(inputs, options),
            tok.resolve_padding(&options.padding).cloned(),
        );
    }
    let Some(pool) = pool() else {
        // unable to get a pool handle, reverting to single threaded
        return EncodeHandle::blocking(
            tok.encode_serial(inputs, options),
            tok.resolve_padding(&options.padding).cloned(),
        );
    };
    static SHARD_BPE: OnceLock<bool> = OnceLock::new();
    let span_pool =
        (matches!(&inputs, Inputs::Single(Input::Single(seq)) if seq.len() >= BPE_SHARD_MIN_BYTES)
            && matches!(&tok.inner.model, Model::BPE(_))
            && *SHARD_BPE.get_or_init(|| std::env::var("HF_PAR_BPE").as_deref() == Ok("1")))
        .then(|| pool.clone());
    // A single long request can already exploit inner Qwen parallelism.
    // Let the normal segment iterator append directly in order, including special IDs.
    if let (Some(pool),Inputs::Single(Input::Single(seq)))=(&span_pool,&inputs)
        && std::env::var_os("OUTER_PLAN").is_none() {
        let mut scratch=tok.get_scratch();
        let result=tok.encode_sequence_with(seq,0,options,&mut scratch,Some(pool))
            .and_then(|tokens|tok.post_process(tokens,None,options));
        return EncodeHandle::blocking(vec![result],tok.resolve_padding(&options.padding).cloned());
    }
    let Plan {
        chunks,
        tasks,
        side_a_len,
        outputs,
        chunk_count,
    } = tok.plan_work(&inputs, options);
    if tasks.len() < 2 {
        if let (Some(span_pool), Inputs::Single(Input::Single(seq))) = (&span_pool, &inputs) {
            let mut scratch = tok.get_scratch();
            let result = tok
                .encode_sequence_with(seq, 0, options, &mut scratch, Some(span_pool))
                .and_then(|tokens| tok.post_process(tokens, None, options));
            return EncodeHandle::blocking(
                vec![result],
                tok.resolve_padding(&options.padding).cloned(),
            );
        }
        return EncodeHandle::blocking(
            tok.encode_serial(inputs, options),
            tok.resolve_padding(&options.padding).cloned(),
        );
    }
    let n_seq = outputs.len();
    let threads = tasks.len().min(pool.current_num_threads());
    let batch = Arc::new(EncodeBatch {
        inputs: Box::new(inputs),
        cancelled: AtomicBool::new(false),
        next_task: CachePadded(AtomicUsize::new(0)),
        options: options.clone(),
        tokenizer: tok.clone(),
        span_pool,
        completion_queue: (0..n_seq)
            .map(|_| AtomicUsize::new(EncodeBatch::NOT_DONE))
            .collect(),
        next_completed: CachePadded(AtomicUsize::new(0)),
        remaining: chunk_count.iter().map(|&uc| AtomicUsize::new(uc)).collect(),
        encodings: (0..n_seq).map(|_| Slot::new(None)).collect(),
        outputs,
        side_a_len,
        chunks,
        tasks,
    });
    for _ in 0..threads {
        let batch = batch.clone();
        pool.spawn(move || {
            let mut scratch = batch.tokenizer.get_scratch();
            while batch.encode_task(&mut scratch) {}
        });
    }
    EncodeHandle::streaming(
        StreamingIter::new(batch),
        tok.resolve_padding(&options.padding).cloned(),
    )
}

#[cfg(feature = "normalizers")]
impl Tokenizer {
    pub fn try_local16(
        &self,
        src: &[u16],
        options: &EncodeOptions,
        convert: fn(&[u16]) -> Option<String>,
    ) -> Option<Result<Encoding>> {
        use crate::pipeline::PreTokenizer;
        use std::sync::atomic::{AtomicBool, Ordering};

        static PAR_BPE: OnceLock<bool> = OnceLock::new();
        static PAR_QWEN: OnceLock<bool> = OnceLock::new();
        static QWEN_COUNT: OnceLock<Option<usize>> = OnceLock::new();

        if src.len() < 131072
            || src.len() > u32::MAX as usize / 3
            || self.resolve_padding(&options.padding).is_some()
            || !matches!(self.inner.model, Model::BPE(_))
            || !matches!(self.inner.normalizers.as_slice(), [super::Normalizer::NFC(_)])
            || self.inner.added_vocabulary.has_normalized_tokens()
            || self
                .inner
                .added_vocabulary
                .get_added_tokens_decoder()
                .values()
                .any(|t| !t.content.is_ascii() || t.single_word || t.lstrip || t.rstrip)
            || !*PAR_BPE.get_or_init(|| std::env::var("HF_PAR_BPE").as_deref() == Ok("1"))
            || !*PAR_QWEN.get_or_init(|| std::env::var("HF_PAR_EARLY_SPLIT").as_deref() == Ok("1"))
        {
            return None;
        }
        let pre_tokenizer = &self.inner.pre_tokenizer;
        let only = match pre_tokenizer {
            PreTokenizer::Sequence(seq) => {
                let mut children = seq
                    .pre_tokenizers()
                    .iter()
                    .filter(|p| !matches!(p, PreTokenizer::None));
                match (children.next(), children.next()) {
                    (Some(child), None) => child,
                    _ => return None,
                }
            }
            other => other,
        };
        if !matches!(only, PreTokenizer::Split(split) if split.is_cl100k_isolated()) {
            return None;
        }

        let pool = pool()?;
        if pool.current_thread_index().is_some() {
            return None;
        }
        let parts = (*QWEN_COUNT.get_or_init(|| {
            std::env::var("HF_BENCH_QWEN_COUNT")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|c| c.clamp(16, 384))
        }))?;
        let mut chunks = Vec::with_capacity(parts);
        let mut start = 0;
        for k in 1..parts {
            let target = (src.len() * k / parts).max(start + 1);
            if let Some(end) = (target..(target + 340).min(src.len())).find(|&i| {
                matches!(src[i], 0x3002 | 0x3001 | 0xff0c)
                    && (0x4e00..=0x9fff).contains(&src[i - 1])
            }) && end > start
            {
                chunks.push(&src[start..end]);
                start = end;
            }
        }
        chunks.push(&src[start..]);
        let n = chunks.len();
        if n < parts.div_ceil(2) {
            return None;
        }
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut output = Vec::with_capacity(src.len() * 3 / 2);
        let mut pending: Vec<Option<Vec<Token>>> = (0..n).map(|_| None).collect();
        pool.in_place_scope(|scope| {
            for _ in 0..pool.current_num_threads().min(n) {
                let (tx, index, inputs, failed) = (tx.clone(), &next, &chunks, &failed);
                scope.spawn(move |_| {
                    let mut scratch = self.get_scratch();
                    while !failed.load(Ordering::Relaxed) {
                        let idx = index.fetch_add(1, Ordering::Relaxed);
                        let Some(&part) = inputs.get(idx) else {
                            break;
                        };
                        let Some(text) = convert(part) else {
                            failed.store(true, Ordering::Relaxed);
                            break;
                        };
                        let mut tokens = Vec::with_capacity(part.len() * 3 / 2);
                        if self
                            .encode_sequence_into(&text, 0, options, &mut scratch, &mut tokens, None)
                            .is_err()
                        {
                            failed.store(true, Ordering::Relaxed);
                            break;
                        }
                        if tx.send((idx, tokens)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let mut ready = 0;
            for (idx, shard) in rx {
                pending[idx] = Some(shard);
                while ready < n {
                    let Some(tokens) = pending[ready].take() else {
                        break;
                    };
                    output.extend(tokens);
                    ready += 1;
                }
            }
            if failed.load(Ordering::Relaxed) || ready != n {
                return None;
            }
            Some(self.post_process(output, None, options))
        })
    }
}
