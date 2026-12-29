"""Replay both real probe replies from the offline qualification log."""
import json
from pathlib import Path
import unittest

from pair import compare

HERE = Path(__file__).resolve().parent


def reply(mode):
    lines = (HERE / "qualification.log").read_text().splitlines()
    line, = (s for s in lines if s.startswith(f"ok   {mode} exit=0 CUDA calls="))
    return line[line.index("{"):].rstrip()


class PairTests(unittest.TestCase):
    def setUp(self):
        self.old, self.new = reply("vectors"), reply("vectors-s30")

    def test_release(self):
        self.assertEqual(compare(self.old, self.new), json.loads(self.old)["output_sha256"])

    def test_no_cpu_digest_requirement(self):
        one, two = map(json.loads, (self.old, self.new))
        for item in (one, two):
            item["output_sha256"] = "a" * 64
            item["relative_l2_squared"][8][1] = 1e-8
        self.assertEqual(compare(json.dumps(one), json.dumps(two)), "a" * 64)

    def test_bit_flip_and_invalid_reports(self):
        good = json.loads(self.new)
        digest = good["output_sha256"]
        flipped = f"{int(digest, 16) ^ 1:064x}"
        for key, value in (("output_sha256", flipped), ("metadata_sha256", "0" * 64),
                           ("probe", "vectors"), ("masked", 214), ("ok", 1), ("quarantined", True),
                           ("rows", 2431), ("halves", 16), ("camp", 3), ("relative_l2_squared", [[0, 0]])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(self.old, json.dumps({**good, key: value}))
        for err in (1.01e-8, -1e-9, float("nan"), float("inf"), False, "0"):
            with self.subTest(err=err), self.assertRaises(ValueError):
                good["relative_l2_squared"][8][1] = err
                compare(self.old, json.dumps(good))

    def test_legacy_or_ambiguous_pair(self):
        legacy = json.loads(self.old)
        del legacy["output_sha256"]
        for before in (json.dumps(legacy), self.new, self.old + "\n" + self.old,
                       '{"ok":false,' + self.old[1:], "", "null"):
            with self.assertRaises(ValueError):
                compare(before, self.new)


if __name__ == "__main__":
    unittest.main()
