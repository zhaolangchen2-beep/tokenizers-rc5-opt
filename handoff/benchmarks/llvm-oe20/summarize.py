"""Run with python summarize.py [raw.jsonl ...] in this directory."""
import json, random, statistics as st, sys
from pathlib import Path
from hashlib import sha256
from itertools import chain

files=sys.argv[1:] or ["results.jsonl"]
cases=set("rust hip h23 h20".split()) if files==["confirm.jsonl"] else set("rust hip g23 g20 h23 h20".split())
reference=json.loads(Path("../upstream-contribution/arm-512k-main.jsonl").read_bytes().splitlines()[0])["rows"]["rc5-optimized"]["samples"]
hashes={line.split()[1].split("/")[0]:line.split()[0] for line in Path("manifest").read_text().splitlines()}
blocks=[]
for f in files:
    for i,line in enumerate(Path(f).read_bytes().splitlines()):
        block=json.loads(line)
        rows=block["rows"]
        if block["block"]!=i or set(rows)!=cases:
            raise ValueError((f,i))
        for k,row in rows.items():
            if hashes[k]!=row["elf_sha256"] or row["samples"].keys()!=reference.keys():
                raise ValueError((i,k))
            for key,v in row["samples"].items():
                if not v["ids_match"] or v["tokens"]!=524288 or reference[key]["ids_sha256"]!=v["ids_sha256"]:
                    raise ValueError((i,k,key))
        blocks.append({k:{key:v for key,v in row["samples"].items()} for k,row in rows.items()})
summary={"rounds":len(blocks),"raw":{f:sha256(Path(f).read_bytes()).hexdigest() for f in files},"latency":{},"paired_reduction_pct":{}}
for k in sorted(cases):
    x=[row for block in blocks for row in block[k].values()]
    t=[v["ns"]/1e6 for v in x]
    summary["latency"][k]=dict(n=len(t),p50_ms=st.median(t),p95_ms=st.quantiles(t,n=100,method="inclusive")[94],cpu_ms=st.median(v["cpu_ns"]/1e6 for v in x),sha256=hashes[k])
for a,b in [("rust","hip"),("g23","g20"),("h23","h20"),("rust","g20"),("rust","h20"),("hip","h20"),("g20","h20"),("rust","g23"),("hip","h23")]:
    if a not in cases or b not in cases:
        continue
    pairs=[[100*(1-block[b][key]["ns"]/block[a][key]["ns"]) for key in reference] for block in blocks]
    rng=random.Random(75013)
    boot=sorted(st.median(chain.from_iterable(rng.choices(pairs,k=len(pairs)))) for _ in range(10000))
    summary["paired_reduction_pct"][a+"->"+b]=[round(v,3) for v in [st.median(chain.from_iterable(pairs)),boot[250],boot[9749]]]
print(json.dumps(summary,indent=2))
