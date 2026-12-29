"""Check the video planner through its CLI. No model weights or devices."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


def estimate(config, index):
    return subprocess.run([sys.executable, "-IB", HERE / "footprint.py", "--video", config, index],
                          text=True, stdout=subprocess.PIPE, check=True).stdout


def small(context, nearest):
    with tempfile.TemporaryDirectory() as folder:
        config, index = Path(folder) / "config.json", Path(folder) / "layout.txt"
        config.write_text(json.dumps({"text_config": {"max_position_embeddings": context, "head_dim": 128,
                                                       "dsa_head_dim": 32, "dsa_topk": nearest}}))
        index.write_text("nano1 2 1000000000 0 0 0 0 0 0 0 0 0 0\n"
                         "projection P 896 640 12 0.15 0 0 0 0 0\n"
                         "attention.indexer_wk.weight H 32 640 0 0\n")
        return estimate(config, index)


class Footprint(unittest.TestCase):
    def test_uneven_split_grows_the_same_workspace_on_both_dies(self):
        # 896 rows split 384/512. Both dies get room for two results of 512
        # words and the guard. Each grows X, Y and scratch twice by 8 KiB.
        # 600 KiB original + 48 KiB growth + 12 KiB tables per die.
        # Die 0 adds 2180 KiB of math and two 4 KiB buffers for picks.
        out = small(7, 6)
        self.assertIn("die 0: tables 12288 B, total system 2916352 B", out)
        self.assertIn("die 1: tables 12288 B, total system 675840 B", out)

    def test_full_attention_needs_no_gather_buffers(self):
        out = small(6, 6)
        self.assertIn("gathered keys and values on die 0: 0 B", out)
        self.assertIn("die 0: tables 12288 B, total system 2908160 B", out)

    def test_copy_stage_is_shared_across_transfers_on_each_die(self):
        # One page of commands and two distinct 1 MiB regions even if the
        # matrices are small. The attention cache belongs to die 0 alone.
        out = small(7, 6)
        self.assertIn("die 0: with copy engine, 2101248 B staging, total system 5017600 B", out)
        self.assertIn("die 1: with copy engine, 2101248 B staging, total system 2777088 B", out)

    def test_published_layout(self):
        model = HERE / "published"
        out = estimate(model / "config.json", model / "layout.txt")
        self.assertIn("367001600 B for 8 layers and 17920 tokens", out)
        self.assertEqual(out.count("streams 11352276992 B in 349 GEMs"), 2)
        self.assertIn("die 0: tables 444657664 B, total system 454393856 B", out)
        self.assertIn("die 1: tables 444657664 B, total system 447959040 B", out)
        self.assertIn("minimum BAR1 383778816 B, minimum free video 11788091392 B", out)
        self.assertIn("minimum BAR1 318767104 B, minimum free video 11421089792 B", out)
        self.assertIn("die 0: with copy engine, 2101248 B staging, total system 456495104 B, 80375808 B left", out)
        self.assertIn("die 1: with copy engine, 2101248 B staging, total system 450060288 B, 86810624 B left", out)


if __name__ == "__main__":
    unittest.main()
