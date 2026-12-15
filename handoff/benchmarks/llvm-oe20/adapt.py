import re,sys
from pathlib import Path
s=Path(sys.argv[1]).read_bytes()
for old,new in [(b', target_mem: none',b''),(b'dead_on_return ',b''),(b'nocreateundeforpoison ',b''),(b'@llvm.lifetime.start.p0(ptr',b'@llvm.lifetime.start.p0(i64 -1, ptr'),(b'@llvm.lifetime.end.p0(ptr',b'@llvm.lifetime.end.p0(i64 -1, ptr')]:
 print(old,s.count(old))
 s=s.replace(old,new)
s=s.replace(b'declare void @llvm.lifetime.start.p0(i64 -1, ptr',b'declare void @llvm.lifetime.start.p0(i64 immarg, ptr').replace(b'declare void @llvm.lifetime.end.p0(i64 -1, ptr',b'declare void @llvm.lifetime.end.p0(i64 immarg, ptr')
s=s.replace(b" +inf",b" 0x7FF0000000000000").replace(b" -inf",b" 0xFFF0000000000000")
s=s.replace(b" f0x",b" 0x")
s=s.replace(b"ptrtoaddr ptr ",b"ptrtoint ptr ")
s=re.sub(rb"memory\([^)\n]*errnomem:[^)\n]*\)",b"",s)
def mask(m):
 line=m[0]
 if line.startswith(b'declare'):
  return line.replace(b'ptr captures(none),',b'ptr captures(none), i32 immarg,')
 return re.sub(rb'(ptr [^,]*align (\d+) [^,]+,)',rb'\1 i32 \2,',line)
s=re.sub(rb'(?m)^.*@llvm\.masked\.(?:load|store)\..*',mask,s)
Path(sys.argv[2]).write_bytes(s)
