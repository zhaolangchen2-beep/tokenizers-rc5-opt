"""Compare the same prompt, output mode and round across the two hosts."""
import json
import random
import statistics as st
from pathlib import Path
from summarize_stages import per_request

base = Path(__file__).resolve().parent


def interval(groups):
    rng = random.Random(5171)
    draws = sorted(st.mean(x for group in rng.choices(groups, k=len(groups)) for x in group)
                   for _ in range(4000))
    return [draws[99], draws[3899]]


def collect(kind):
    machines = [[json.loads(l) for l in (base / f"cmp-{arch}-{kind}.jsonl").read_text().splitlines()]
                for arch in ("arm", "x86")]
    assert len(machines[0]) == len(machines[1]) == 12
    for i,(a,b) in enumerate(zip(*machines)):
        assert a["round"] == b["round"] == i and a["original"]["digests"] == b["original"]["digests"]
        assert len(a["original"]["affinity"]) == len(b["original"]["affinity"]) == 16
    if kind == "plain":
        ret = {}
        for mode in ("encode", "list", "numpy"):
            times = [[[v["wall_ns"]/1e6 for v in row["original"]["measurements"][mode]]
                      for row in host] for host in machines]
            for a,b in zip(*machines):
                assert [v["request"] for v in a["original"]["measurements"][mode]] == [
                    v["request"] for v in b["original"]["measurements"][mode]]
            diffs = [[a-b for a,b in zip(*blocks)] for blocks in zip(*times)]
            flat = [[x for block in host for x in block] for host in times]
            ret[mode] = {"p50":list(map(st.median,flat)),"mean":list(map(st.mean,flat)),
                         "mean_delta_ci_ms":interval(diffs)}
        return ret
    blocks = []
    previous = {}
    for i,(a,b) in enumerate(zip(*machines)):
        diffs = []
        for left,right in zip(a["rows"],b["rows"],strict=True):
            assert (left["request"],left["previous"]) == (right["request"],right["previous"])
            aa,bb=per_request(left),per_request(right)
            diffs.append({k:aa[k]-bb[k] for k in aa})
            for host,entry in (("arm",aa),("x86",bb)):
                previous.setdefault((host,left["previous"]),[]).append(entry["other"])
        blocks.append(diffs)
    ret={k:{"mean_ms":st.mean(x[k] for block in blocks for x in block),
            "ci_ms":interval([[x[k] for x in block] for block in blocks])} for k in blocks[0][0]}
    ret["other_by_previous_output"]={str(k):[len(v), st.median(v)] for k,v in previous.items()}
    return ret


if __name__ == "__main__":
    print(json.dumps({k:collect(k) for k in ("plain","trace")},indent=2))
