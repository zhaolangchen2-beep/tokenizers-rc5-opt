from pathlib import Path
import json, statistics, sys
for stage, names in [('pair',['rc','rc8','main','main8']),('adapt',['main8','gate','single','short'])]:
    records={}
    for i in range(10):
        for name in names:
            p=Path(stage)/f'{i}-{name}'
            if not p.exists():continue
            for row in p.read_text().splitlines():
                lang,size,digest,p50,p99=row.split()
                item=records.setdefault(f'{lang}-{size}',{'digest':digest})
                assert digest==item['digest']
                item.setdefault(name,[]).append([int(p50),int(p99)])
    if not records:continue
    for key,item in sorted(records.items()):
        print(stage,key,end=" ")
        for a,b in ([('rc','rc8'),('main','main8'),('rc','main')] if stage=='pair' else [('main8',v) for v in names[1:]]):
            x=item.get(a,[]);y=item.get(b,[])
            if x and y:print(f'{statistics.median(100*(1-j[0]/i[0]) for i,j in zip(x,y)):+.2f}',end=' ')
        print()
    if all(len(item.get(n,[]))==10 for item in records.values() for n in names) and len(records)==9:
        Path(stage+'.json').write_text(json.dumps(records))
