"""Single-CPU tokbench and three-pass measurements for the PR 2765 matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess

BPE = ("gpt2", "llama-3", "deepseek-v4")
CONTROLS = ("bert-base-uncased", "t5-base")
CORPORA = ("agentic-swe", "chinese", "english", "japanese", "korean", "thai")
PASSES = ("pass1", "pass2", "pass3")
ORDERS = ("ABC", "CBA", "BAC", "CAB", "ACB", "BCA", "ABC", "CBA", "BAC", "CAB")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(smoke=False):
    models = BPE[:1] if smoke else BPE + CONTROLS
    corpora = CORPORA[1:3] if smoke else CORPORA
    return [(m, c) for m in models for c in corpora]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(data, cells):
    paths = {data / "models" / m / "tokenizer.json" for m, _ in cells}
    paths.update(data / "fixtures" / (c + ".txt") for _, c in cells)
    missing = [str(p) for p in sorted(paths) if not p.is_file() or not p.stat().st_size]
    require(not missing, "Missing inputs:\n" + "\n".join(missing))
    return {str(p.relative_to(data)): digest(p) for p in sorted(paths)}


def long_passes(raw, size):
    pos = 0
    result = {}
    for name in PASSES:
        require(pos + 16 <= len(raw), "Missing pass")
        ns, length = struct.unpack_from("<QQ", raw, pos)
        pos += 16
        end = pos + length
        require(ns > 0 and 8 < length and end <= len(raw), "Bad pass frame")
        payload = memoryview(raw)[pos:end]
        ident = hashlib.sha256(payload).hexdigest()
        count = 0
        while pos < end:
            require(pos + 8 <= end, "Incomplete chunk")
            n, = struct.unpack_from("<Q", raw, pos)
            count += n
            pos += 8 + 4 * n
        require(pos == end and count > 0, "Invalid token count")
        result[name] = [size * 1e9 / ns / 2**20, ident, count]
    require(pos == len(raw), "Trailing data")
    require(len({tuple(r[1:]) for r in result.values()}) == 1, "IDs changed between passes")
    return result


def encode(path, model, corpus):
    run, = json.loads(path.read_text())["runs"]
    info = run["dataset_metadata"]
    require((info["model"], info["corpus"], info["reps"], info["warmup"]) ==
            (model, corpus, 5, True), "Unexpected tokbench settings")
    engines = {r["tokenizer_name"]: r for r in run["results"]}
    require(set(engines) == {"pipeline", "hf-tokenizers"} and len(run["results"]) == 2,
            "Missing or duplicate engine")
    for r in engines.values():
        require(r["verified"] is True and r["total_tokens_produced"] > 0 and r["ids_hash"],
                "Unverified output")
    require(len({(e["ids_hash"], e["total_tokens_produced"]) for e in engines.values()}) == 1,
            "Reference ID mismatch")
    e = engines["pipeline"]
    return [e["mbps"], e["ids_hash"], e["total_tokens_produced"]]


def run(args):
    cells = plan(args.smoke)
    files = inputs(args.data, cells)
    for arm in "ABC":
        revision = (args.bins / arm / "revision").read_text().strip()
        expected = args.candidate if arm == "B" else args.base
        require(len(revision) == 40 and revision == expected, f"Wrong revision for {arm}")
    require(args.base != args.candidate, "Need distinct source revisions")
    paths = {f"{arm}/{tool}": (args.bins / arm / tool).resolve()
             for arm in "ABC" for tool in ("tokbench", "long_run")}
    for tool in ("tokbench", "long_run"):
        require(not paths["A/" + tool].samefile(paths["C/" + tool]), "Rebuild control C separately")
    hashes = {name: digest(p) for name, p in paths.items()}
    cpu, = os.sched_getaffinity(0)
    meta = dict(arch=platform.machine(), cpu=cpu, host=args.host, os=platform.freedesktop_os_release()["PRETTY_NAME"],
                base=args.base, candidate=args.candidate, build=args.build, smoke=args.smoke,
                inputs=files, binaries=hashes)
    args.out.mkdir()
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    with (args.out / "rows.jsonl").open("x") as log:
        for i, order in enumerate(ORDERS[:1] if args.smoke else ORDERS):
            for model, corpus in cells[i:] + cells[:i]:
                fixture = args.data / "fixtures" / (corpus + ".txt")
                row = dict(block=i, order=order, model=model, corpus=corpus, arms={})
                for arm in order:
                    out = args.out / f"{i}-{model}-{corpus}-{arm}.json"
                    subprocess.run([paths[arm + "/tokbench"], "measure", "encode", "--models",
                                    args.data / "models", "--corpora", args.data / "fixtures",
                                    "--engine", "pipeline", "--compare-to", "hf-tokenizers",
                                    "--model", model, "--corpus", corpus, "--reps", "5",
                                    "--no-memory", "--out", out], check=True)
                    values = {"encode": encode(out, model, corpus)}
                    if model in BPE:
                        raw = subprocess.check_output([paths[arm + "/long_run"],
                            args.data / "models" / model / "tokenizer.json", fixture])
                        values.update(long_passes(raw, fixture.stat().st_size))
                    row["arms"][arm] = values
                for metric in values:
                    require(len({tuple(v[metric][1:]) for v in row["arms"].values()}) == 1,
                            f"IDs differ: {model} {corpus} {metric}")
                print(json.dumps(row), file=log, flush=True)
    require(files == inputs(args.data, cells) and hashes == {k: digest(v) for k, v in paths.items()},
            "Inputs or binaries changed")
    (args.out / "complete").write_text(digest(args.out / "rows.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("data", "bins", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("base", "candidate", "host", "build"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--smoke", action="store_true", help="GPT-2 zh/en only, never eligible")
    run(parser.parse_args())
