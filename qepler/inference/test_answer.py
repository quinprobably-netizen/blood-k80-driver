"""No device, network or weights. Use a trace of the expected size and plant faults."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import answer as a

STATUS = b'qmodel: 5233 projections, 15149056 rows compared, 1201 matrices loaded, 1100 displaced\n'


class TestAnswer(unittest.TestCase):
    def setUp(self):
        self.trace = bytearray(32825344)
        struct.pack_into('<f', self.trace, 13125 * 4, 18.21)

    def test_reference(self):
        row = json.loads(a.receipt(self.trace, STATUS))
        self.assertEqual(row['token'], 13125)
        self.assertAlmostEqual(row['score'], 18.21, places=5)
        for change in (dict(prompt='1'), dict(loaded=0), dict(displaced=0), dict(trace_sha256='xx'), dict(rows=10),
                       dict(score=float('nan')), dict(token=17), dict(extra=True)):
            with self.assertRaises(ValueError):
                a.validate({**row, **change})

    def test_wrong_answers(self):
        for pos, value in ((13125, 17.85), (13125, 18.57), (123, 19.0), (262143, float('nan'))):
            with self.subTest(pos=pos, value=value), self.assertRaises(ValueError):
                trace = self.trace.copy()
                struct.pack_into('<f', trace, pos * 4, value)
                a.receipt(trace, STATUS)

    def test_partial_run(self):
        for status in (STATUS + b'warning\n', STATUS.replace(b'5233', b'5232'), STATUS.replace(b'15149056', b'0')):
            with self.assertRaises(ValueError):
                a.receipt(self.trace, status)
        with self.assertRaises(ValueError):
            a.receipt(self.trace[:-4], STATUS)

    def test_files(self):
        for name, digest in a.PINS.items():
            root = HERE if name == 'weights.sha256' else HERE.parents[1] / 'layer2/engine/published'
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            a.verify_weights(HERE, b'not a manifest')


if __name__ == '__main__':
    unittest.main()
