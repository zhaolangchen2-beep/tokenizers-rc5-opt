
#[test]
fn compact_bpe_queue_preserves_tokens_at_link_limit() {
    use super::merge_hot_cold_queue::{Entry, QueueScratch};

    assert_eq!(std::mem::size_of::<Entry<u16>>(), 20);
    assert_eq!(std::mem::size_of::<Entry<u32>>(), 24);

    let model = hello(BpeConfig::default()).unwrap();
    let limit = usize::from(u16::MAX);
    for len in [limit - 1, limit, limit + 1] {
        let words = len / 5;
        let tail = len % 5;
        let input = "hello".repeat(words) + &"h".repeat(tail);
        let expected = [vec![7; words], vec![0; tail]].concat();
        assert_eq!(pipeline_ids(&model, &input), expected);

        let mut queue = QueueScratch::default();
        model.merge_word(&input, &mut Vec::new(), &mut queue);
        assert_eq!(queue.entries.len(), if len <= limit { len - 1 } else { 0 });
        assert_eq!(queue.wide_entries.len(), if len > limit { len - 1 } else { 0 });
    }
}
