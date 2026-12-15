import sys, os, time, json, random, hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
guard=Path('/tmp/tok-rc5-sve2.Uci20nvR')
assert hashlib.sha256((guard/'verify204.py').read_bytes()).hexdigest()=='ee433419f75fce16a51baf31f846a578aebdb846ce1bd202de954bcf70ec898f'
sys.path.insert(0,str(guard))
import verify204 as g
protected=g.protected()
print('protected',len(protected),flush=True)
cpus=sorted(g.WATCH_CPUS)
order=list(g.CPUS)+sorted(set(cpus)-set(g.CPUS))
cases=sys.argv[3:]
with open(sys.argv[1],'x') as out:
 for block in range(int(sys.argv[2])):
  rows={}
  random.Random(71024+block).shuffle(cases)
  for case in cases:
   env=dict(os.environ,PYTHONPATH=str(base/case),PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",MALLOC_ARENA_MAX="2",OMP_NUM_THREADS="1",HF_PAR_BPE="1",HF_PAR_QWEN="1",HF_FUSED_SIMD="1",HF_NFC_SIMD="1",HF_PAR_BPE_TRACE="0",HF_BENCH_BPE_CACHE_CAPACITY="1024",HF_BENCH_WORKERS="16",HF_BENCH_QWEN_KIB="32",HF_BENCH_QWEN_COUNT="48",HF_BENCH_QWEN_COPY="0",HF_BENCH_WORKER_CPUS=",".join(map(str,order)))
   cmd=["chrt","--other","0","/usr/bin/python3.11",str(base/"bench_512k.py"),"worker",case,str(block),str(guard/"inputs")]
   for trial in range(32):
    try:
     if not rows or trial:g.ensure_window()
     data,_=g.guarded(cmd,cpus,env,protected)
     break
    except RuntimeError as e:
     if trial==31 or not str(e).startswith(("Foreign work","Candidate cores or memory are busy","Host memory pressure rose","Host memory headroom fell")):raise
     print('skip',block,case,str(e)[:90],flush=True)
     time.sleep(4)
   row=json.loads(data)
   if row["elf_sha256"]!=hashlib.sha256((base/case/"tokenizers/tokenizers.abi3.so").read_bytes()).hexdigest():raise ValueError(case)
   if len(row["samples"])!=5 or not all(s['ids_match'] and s['tokens']==524288 for s in row["samples"].values()):raise ValueError(case)
   rows[case]=row
  print(json.dumps(dict(block=block,rows=rows)),file=out,flush=True)
  print(block,{k:round(sum(s["ns"] for s in r["samples"].values())/5e6,3) for k,r in rows.items()},flush=True)
if g.protected()!=protected:raise RuntimeError("container change")
