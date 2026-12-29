"""Exercise the published architecture with pooled random data and the emulated driver, inside box.sh."""
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import published
from verify import card, image, insist
from verify_progress import recorded

# layer2/engine/check-decode/published.log, the saved scalar Blood run.
# This tests offload parity. The separate original C++ comparison in that log still fails.
INDEX = "1bae3c4660dc60851f593628008843f04cf4024caff8d9295bd191e8173ce738"
TRACE = "5c1bf60585ac50c4991e6891f4dc38db179a906a6eeb21b37724db4bb611db6a"
# layer2/fitq37/check-parity/README.md, exact match with unchanged C++ reference (all 90 arrays).
EXACT_TRACE = "4fe7312660d05bcfbf96b0ad6030a9b929770a88c623a008c35eeb8f64b476ea"


def main():
    exact = "--exact" in sys.argv[1:]
    if len(sys.argv[1:]) > int(exact):
        raise SystemExit("usage: full_trace.py [--exact]")
    input_name = "fitq_compat_input" if exact else "fitq_input"
    project_prefix = "fitq_compat_project_" if exact else "fitq_project_"
    want_trace = EXACT_TRACE if exact else TRACE
    codes = image(exact=exact)
    root = Path("large-exact" if exact else "large")
    root.mkdir()
    index = root / "index"
    published.make(Path("published/layout.txt"), root, [5, 1000, 262143])
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    insist(digest == INDEX, "the synthetic layout changed", digest)
    print(f"40 layers, 29664 tensors, synthetic weights, two feeds, {'exact compat' if exact else 'default'} mode, CPU row checks enabled")
    # Deliberately smaller than the working set. A single lm_head half needs 303080320 bytes.
    # verify.py and verify_progress.py show on small runs that the option changes nothing else.
    kept = Path("large-exact-progress" if exact else "large-progress")
    mode = ["--exact"] if exact else []
    run = card(*mode, "--progress", kept, "--bank", 320 << 20, "trace", "published/config.json", index, root, "5,262143", "1000", timeout=5400)
    digest = hashlib.sha256(run.out).hexdigest()
    print(run.err.decode().strip())
    print(f"{len(run.launches)} launches, {len(run.out)} trace bytes, SHA-256 {digest}")
    insist(len(run.out) == 33812480 and digest == want_trace, "scores or recurrent/attention caches differ", digest)
    projections, rows, loaded, displaced = run.work
    # 872 packed products per token, then the output head once per feed.
    insist((projections, rows) == (2618, 7967744), run.work)
    insist(loaded > displaced > 0 and len(run.launches) == 4 * projections, run.work)
    for a, b, c, d in zip(*[iter(run.launches)] * 4, strict=True):
        insist((a.die, b.die, c.die, d.die) == (0, 0, 1, 1) and a.func == c.func == input_name
               and b.func == d.func and b.func.startswith(project_prefix), a, b, c, d)
        for launch in (a, b, c, d):
            insist(launch.code == codes[launch.func], launch)
    label = "exact original C++ reference" if exact else "saved scalar Blood trace"
    print(f"PASS: emulated dual-die scores and caches match the {label}")
    row = recorded(kept.read_bytes(), run, "published/config.json", [2, 1], 2, exact=exact)
    print("seconds in each phase, with this machine as the host and the emulator as the card:",
          ", ".join(f"{name} {phase['s']:.1f}" for name, phase in row["phases"].items()))
    print(f"PASS: progress recorded {row['progress']['projections']} projections and {row['progress']['rows_compared']} checked rows")


if __name__ == "__main__":
    main()
