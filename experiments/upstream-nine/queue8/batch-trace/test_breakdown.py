from pathlib import Path
import tempfile
import unittest

from breakdown import read, summarize

RAW = Path(__file__).parent / "x86_64" / "trace.out"


class TraceTests(unittest.TestCase):
    def test_complete(self):
        rows = list(summarize(RAW))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0][2][1], 0)
        self.assertGreater(rows[-1][2][1], 0)

    def test_missing_or_overlapping_times(self):
        lines = RAW.read_text().splitlines()
        fields = lines[0].split()
        fields[6] = str(int(fields[6]) + 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "broken"
            for first in ["", " ".join(fields) + "\n"]:
                path.write_text(first + "\n".join(lines[1:]))
                with self.assertRaises(ValueError):
                    read(path)


if __name__ == "__main__":
    unittest.main()
