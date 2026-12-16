from pathlib import Path
import shutil
for v in ['gate','single','short']:
    root=Path(v)
    shutil.copytree('main8',root,symlinks=True)
    p=root/'tk-encode/src/models/bpe/model.rs'
    s=p.read_text()
    if v=='gate':
        assert 'GATE_ASCII: u16 = 24' in s
        p.write_text(s.replace('GATE_ASCII: u16 = 24','GATE_ASCII: u16 = 12'))
        continue
    b=root/'tk-encode/src/models/bpe/serialization.rs'
    t=b.read_text()
    if v=='single':
        field='Box<[u32]>'
        init='vec![u32::MAX; 128].into_boxed_slice()'
        setup="""for i in 0u8..128 {
            let (key, hash) = crate::vocab::bucket_vocab_store::key_and_hash(&[i]);
            if let Some((id, true)) = built.vocab.get_keyed_foldable(key, hash) {
                built.direct[i as usize] = id;
            }
        }"""
        anchor='            let (key, hash) =\n                key_and_hash_readable'
        code="""if sequence.len()==1 {
                let id=self.direct[sequence.as_bytes()[0] as usize];
                if id!=u32::MAX {
                    unsafe { destination.write(Token::from(id)) };
                    cursor+=1;
                    destination=unsafe{destination.add(1)};
                    continue;
                }
            }"""
    else:
        field='Box<[(u64,u32)]>'
        init='vec![(0,u32::MAX); 4096].into_boxed_slice()'
        setup="""for id in (0..built.vocab.id_space().min(32768) as u32).rev() {
            let Some(bytes)=built.vocab.id_to_token_bytes(id) else {continue};
            if bytes.len()>7 || bytes.is_empty(){continue;}
            let (key,hash)=crate::vocab::bucket_vocab_store::key_and_hash(bytes);
            if built.vocab.get_keyed_foldable(key,hash)==Some((id,true)){
                built.direct[(hash>>52) as usize]=(key,id);
            }
        }"""
        anchor='            // Fold before cache.'
        code="""let (stored,id)=self.direct[(hash>>52) as usize];
            if stored==key && id!=u32::MAX {
                unsafe { destination.write(Token::from(id)) };
                cursor+=1;
                destination=unsafe{destination.add(1)};
                continue;
            }"""
    assert s.count(anchor)==1
    p.write_text(s.replace('pub struct BPE {','pub struct BPE {\n    pub(super) direct:'+field+',').replace(anchor,'            '+code+'\n'+anchor))
    b.write_text(t.replace('byte_to_gate: build_byte_to_gate(),','byte_to_gate: build_byte_to_gate(),\n            direct:'+init+',').replace('        Ok(built)','        '+setup+'\n        Ok(built)'))
