import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from matrix import chunks, SIZES
from report import report


class GateTests(unittest.TestCase):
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
