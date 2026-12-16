use std::{fs,time::Instant};
use tk_encode::pipeline::EncodeOptions;
fn main() -> tk_encode::Result<()> {
    tk_encode::parallelism::set_max_threads(1);
    let model=tk_convert::canonicalize_file("data/models/qwen25/tokenizer.json")?;
    let opts=EncodeOptions::no_specials().without_padding().without_truncation();
    let mut cases=Vec::new();
    for name in ["english","chinese","mixed"] {
        let text=fs::read_to_string(format!("fixtures/{name}.txt"))?;
        for (size,n) in [(512,1000),(16384,250),(262144,18)] {
            let mut docs=Vec::new();
            let mut pos=0;
            for _ in 0..=n {
                let mut end=pos+size;
                while !text.is_char_boundary(end) {end-=1;}
                docs.push(text[pos..end].to_string());
                pos=end;
            }
            cases.push((name,size,docs));
        }
    }
    let shift=std::env::args().nth(1).unwrap().parse::<usize>()?;
    cases.rotate_left(shift%9);
    for (name,size,docs) in cases {
        let tokenizer=tk_serialize::from_json(&model)?;
        let mut out=Vec::new();
        tokenizer.encode_into(&docs[0],&opts,&mut out)?;
        let mut times=Vec::new();
        let mut hash=0xcbf29ce484222325_u64;
        // RESET
        for doc in &docs[1..] {
            out.clear();
            let t=Instant::now();
            tokenizer.encode_into(doc,&opts,&mut out)?;
            times.push(t.elapsed().as_nanos());
            for id in std::iter::once(out.len() as u32).chain(out.iter().map(|t|t.id())) {
                hash=(hash^u64::from(id)).wrapping_mul(1099511628211);
            }
        }
        times.sort_unstable();
        print!("{name} {size} {hash:x} {} {} ",times[(times.len()-1)/2],times[(times.len()*99).div_ceil(100)-1]);
        // DUMP
        println!();
    }
    Ok(())
}
