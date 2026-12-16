import contextlib
import io
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import report
from run import BPE, ORDERS, PASSES, inputs, long_passes, plan

ROOT = Path(__file__).parent


def records():
    cells = plan()
    for block, order in enumerate(ORDERS):
        for model, corpus in cells[block:] + cells[:block]:
            arms = {}
            for name in order:
                rate = 110 if name == "B" else 100
                values = {"encode": [rate, "ab" * 8, 7]}
                if model in BPE:
                    values.update({k: [rate, "ab" * 32, 7] for k in PASSES})
                arms[name] = values
            yield dict(block=block, order=order, model=model, corpus=corpus, arms=arms)


class Acceptance(unittest.TestCase):
    def test_real_smoke_is_not_eligible(self):
        report.load(ROOT / "smoke", True)
        with self.assertRaises(ValueError):
            report.load(ROOT / "smoke")

    def test_missing_inputs(self):
        with self.assertRaisesRegex(ValueError, "deepseek-v4"):
            inputs(ROOT / "smoke", plan())

    def test_design(self):
        rows = list(records())
        self.assertEqual(len(rows), 300)
        values, ids = report.validate(rows, False)
        self.assertEqual(len(values), 30 + 3 * 18)
        self.assertEqual(len(ids), 48)
        for arms in values.values():
            self.assertEqual(len(arms["A"]), 10)
        self.assertAlmostEqual(report.geometric([100, -50]), 0)
        self.assertAlmostEqual(report.stats(values["gpt2", "english", "pass3"])[0], 10)

    def test_incomplete_and_mismatched(self):
        rows = list(records())
        with self.assertRaises(ValueError):
            report.validate(rows[:-1], False)
        rows[0]["arms"]["B"]["pass3"][1] = "ff" * 32
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            report.validate(rows, False)

    def test_pass_frames(self):
        frame = struct.pack("<QQQI", 1000, 12, 1, 42)
        self.assertEqual(long_passes(frame * 3, 4096)["pass2"][2], 1)
        for payload in [frame, frame * 3 + b"x", (frame * 3)[:-1],
                        frame * 2 + frame[:-1] + b"x"]:
            with self.assertRaises(ValueError):
                long_passes(payload, 4096)

    def test_existing_hold_survives_full_matrix(self):
        nine = ROOT.parent / "upstream-nine/queue8/batch-trace"
        values, ids = report.validate(list(records()), False)

        def fake_load(folder):
            arch = folder.name
            b = json.loads((nine / arch / "meta.json").read_text())["binaries"]
            return dict(arch=arch, base="base", candidate="cand", inputs={}, host=arch, os="test",
                        build="test", binaries={"A/tokbench": b["base-" + arch],
                                                "B/tokbench": b["cand-" + arch]}), values, ids

        output = io.StringIO()
        with patch.object(report, "load", fake_load), contextlib.redirect_stdout(output):
            self.assertFalse(report.report(ROOT, nine))
        self.assertIn("english-16384 batch_rate -1.242%", output.getvalue())
        self.assertIn("HOLD", output.getvalue())
