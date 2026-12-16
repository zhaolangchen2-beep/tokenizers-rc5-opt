use std::{fs,time::Instant,thread,time::Duration};
use tk_encode::pipeline::EncodeOptions;
fn main()->tk_encode::Result<()> {
    tk_encode::parallelism::set_max_threads(1);
    let model = tk_convert::canonicalize_file("data/models/qwen25/tokenizer.json")?;
    let opts = EncodeOptions::no_specials();
    let tokenizer = tk_serialize::from_json(&model)?;
    let text=fs::read_to_string("fixtures/chinese.txt")?;
    let mut out=Vec::new();
    let mut docs=Vec::new();
    let mut pos=0;
    for _ in 0..19 {
        let mut end=pos+262144;
        while !text.is_char_boundary(end) {end-=1;}
        docs.push(&text[pos..end]);pos=end;
    }
    tokenizer.encode_into(docs[0],&opts,&mut out)?;
    let go=std::env::args().nth(1).unwrap();
    fs::write(format!("{go}.ready"),b"")?;
    for _ in 0..500 {
        if std::path::Path::new(&go).exists(){break;}
        thread::sleep(Duration::from_millis(10));
    }
    assert!(std::path::Path::new(&go).exists());
    let mut ns=Vec::new();
    for _ in 0..24 {
        for doc in &docs[1..] {
            out.clear();
            let t=Instant::now();
            tokenizer.encode_into(doc,&opts,&mut out)?;
            std::hint::black_box(&out);
            ns.push(t.elapsed().as_nanos());
        }
    }
    ns.sort_unstable();
    println!("{} {}",ns.len(),ns[ns.len()/2]);Ok(())
}
