import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from itertools import permutations

from matrix import chunks, SIZES
from report import report
from calibration import CELLS, metric, calibrated


class GateTests(unittest.TestCase):
    def test_noise(self):
        rows = [{"A": [100, 200, 100, 4], "C": [102, 202, 102, 4],
                 "B": [101, 210, 105, 4]} for _ in range(12)]
        self.assertEqual(metric(rows, 0)[-1], "pass")
        self.assertEqual(metric(rows, 1)[-1], "regression")
        self.assertEqual(metric(rows, 2)[-1], "regression")
        for r in rows[:5]:
            r["B"][1] = 190
        self.assertEqual(metric(rows, 1)[-1], "repeat")

    def test_balanced_matrix(self):
        rows = [dict(block=i, order="".join(order),
                     rows={k: {a: [100, 200, 100, 4] for a in order} for k in CELLS})
                for i, order in enumerate(list(permutations("ABC")) * 2)]
        self.assertTrue(calibrated(rows, lambda _: None))
        extra = [dict(block=r["block"], order=r["order"],
                      rows={k: {arm: [100, 4] for arm in "ABC"} for k in CELLS})
                 for r in rows]
        self.assertTrue(calibrated(rows, lambda _: None, extra))
        extra[1]["rows"]["mixed-512"]["A"][1] = 3
        with self.assertRaises(ValueError):
            calibrated(rows, repeat=extra)
        for row in rows:
            row["rows"]["english-512"]["B"][2] += 1
        self.assertFalse(calibrated(rows, lambda _: None))
        rows[0]["rows"]["english-512"]["B"][3] += 1
        with self.assertRaises(ValueError):
            calibrated(rows)
        del rows[0]["rows"]["english-512"]
        with self.assertRaises(ValueError):
            calibrated(rows)
        with self.assertRaises(ValueError):
            calibrated(rows[1:])

    def test_utf8_chunks(self):
        text = "中文ABC🙂" * 100
        parts = list(chunks(text))
        self.assertTrue(parts)
        self.assertTrue(text.startswith("".join(parts)))
        self.assertTrue(all(252 <= len(part.encode()) <= 255 for part in parts))

    def test_strict_screen(self):
        records = [
            dict(block=i, corpus=lang, bytes=size, samples=n,
                 baseline=[10, 20], candidate=[9, 18])
            for lang in ("chinese", "english", "mixed")
            for size, n in SIZES
            for i in range(2)
        ]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "records.jsonl"

            def check():
                path.write_text("\n".join(map(json.dumps, records)))
                return report(path, 2)

            self.assertTrue(check())
            records[0]["candidate"][1] = 40
            self.assertFalse(check())
            records[1]["candidate"][1] = 40
            self.assertFalse(check())
            records[0] = records[1]
            with self.assertRaises(ValueError):
                check()
            records.pop()
            with self.assertRaises(ValueError):
                check()


if __name__ == "__main__":
    unittest.main()
