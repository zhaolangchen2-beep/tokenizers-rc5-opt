from pathlib import Path
import shutil
for prefix in ("rc","main"):
    root=Path(prefix+'stat')
    shutil.copytree(prefix+'8',root,symlinks=True,dirs_exist_ok=True)
    src=root/'tk-encode/src'
    with (src/'lib.rs').open('a') as f:
        f.write("""
pub mod qprof {
    use std::sync::atomic::{Ordering,AtomicU64};
    static C:[AtomicU64;20]=[const{AtomicU64::new(0)};20];
    pub fn add(i:usize){ C[i].fetch_add(1,Ordering::Relaxed); }
    pub fn report()->[u64;20]{std::array::from_fn(|i|C[i].swap(0,Ordering::Relaxed))}
}
""")
    bpe=src/'models/bpe'
    p=bpe/'model.rs'
    s=p.read_text()
    for pat,idx in [('for (span, sequence) in pre_tokens.iter() {',0),
                    ('if let Some(id) = self.fold_id_keyed(key, hash) {',1),
                    ('ProbeEmit::Hit(ids) => {',2),('if sequence.len() > gate as usize {',3)]:
        assert pat in s,pat
        s=s.replace(pat,pat+f'crate::qprof::add({idx});')
    for pat,idx in [('let first_merge = self.convert_multipass',4),('self.convert_queue(sequence',5)]:
        assert pat in s
        s=s.replace(pat,f'if gate==GATE_ASCII {{crate::qprof::add({idx});}}'+pat)
    s=s.replace('let first_merge = self.convert_multipass','crate::qprof::add(6);let first_merge = self.convert_multipass')
    p.write_text(s)
    p=bpe/'merge_hot_cold_queue.rs'
    s=p.read_text()
    for pat,insert in [('fn push(&mut self, key: u64) {','crate::qprof::add(7);crate::qprof::add(8+(self.used+self.hot.len()).min(8));'),
                       ('for item in self.inline {','crate::qprof::add(17);'),
                       ('self.used -= 1;','crate::qprof::add(18);'),('} else if self.used == 0 {','crate::qprof::add(19);')]:
        assert pat in s
        s=s.replace(pat,pat+insert)
    p.write_text(s)
