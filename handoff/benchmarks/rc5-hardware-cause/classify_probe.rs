use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

mod qwen_fused {
    #[derive(Clone, Copy, Default)]
    pub struct Planes { pub cont: u64, pub p0: u64, pub p1: u64, pub p2: u64 }
}
#[cfg(target_arch="aarch64")]
#[path="qwen_sve2.rs"]
mod backend;
#[cfg(target_arch="x86_64")]
#[path="qwen_avx512.rs"]
mod backend;
#[path="classify_masks.rs"]
mod masks;

fn main() {
    let mut payload = Vec::new();
    io::stdin().read_to_end(&mut payload).unwrap();
    let mut bytes = payload.as_slice();
    let mut prompts = Vec::new();
    while !bytes.is_empty() {
        let len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        prompts.push(&bytes[4..4+len]);
        bytes = &bytes[4+len..];
    }
    assert_eq!(prompts.len(), 5);
    // Use the same table dimensions and warm-cache accesses; values affect only output bits.
    let tables = black_box(std::array::from_fn(|row| std::array::from_fn(|col| ((row+col)%8) as u8)));
    assert!(backend::supported());
    for round in 0..12 {
        for offset in 0..2 {
            let full = (round+offset)%2 == 0;
            let start = Instant::now();
            let mut ok = 0usize;
            let mut blocks = 0usize;
            for text in &prompts {
                for i in (0..text.len().saturating_sub(65)).step_by(64) {
                    let w = black_box(&text[i..i+66]);
                    let value = if full { unsafe { backend::classify64(w,&tables) } }
                                else { unsafe { masks::classify64(w,&tables) } };
                    ok += black_box(value).is_some() as usize;
                    blocks += 1;
                }
            }
            println!("{round},{full},{blocks},{ok},{}", start.elapsed().as_nanos());
        }
    }
}
