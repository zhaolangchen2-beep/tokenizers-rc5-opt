"""Run one tokenizer-only measurement under the existing 204 observer."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(rows):
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", type=Path, required=True)
    parser.add_argument("--lanes", type=int, choices=(1, 8, 16), required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a measurement command is required")
    sys.path.insert(0, str(args.deploy.resolve()))
    import verify204 as guard

    base = guard.protected()
    cpus = sorted(guard.WATCH_CPUS) if args.lanes == 16 else guard.CPUS[:args.lanes]
    proof = dict(start=datetime.now(timezone.utc).isoformat(), label=args.label, cpus=cpus,
                 observer=sorted(os.sched_getaffinity(0)), containers=len(base), before=digest(base))
    try:
        proof["idle_pct_busy"] = guard.ensure_window()
        stdout, stderr = guard.guarded(command, cpus, os.environ.copy(), base)
        print(stdout, end="")
        print(stderr, end="", file=sys.stderr)
        proof["status"] = "complete"
    except Exception as exc:
        proof.update(status="stopped", reason=str(exc))
        raise
    finally:
        after = guard.protected()
        proof.update(end=datetime.now(timezone.utc).isoformat(), after=digest(after))
        with args.proof.open("a") as out:
            print(json.dumps(proof), file=out)
        if after != base:
            raise RuntimeError("Protected container state changed")


if __name__ == "__main__":
    main()
