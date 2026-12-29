"""Offline checks of --shared-workspace and --fuse-pairs in box.sh against qepler/emulate."""
import hashlib
import os
import re
import subprocess
from pathlib import Path

from verify import CLEAN, card, calls, insist, scalar
from verify_serve import ServeSession, assert_replies_bitwise, assert_top_matches_compat, compat_top, scalar_ask, scalar_serve
import wire

PAIRED_PIN = "2320d231a628479247f02cc3d63574f6e28135b6a64bc183a298c9f299f7deba"
COMPAT_PAIRED_PIN = "6c21803f315420df87af10c65340afc47becd906eb70e01f235b66e512aa4c2f"
PUBLISHED_VRAM = 11441 * 1024 * 1024


def check_images():
    for flags, pin, path in (
        (["--fuse-pairs", "cubin"], PAIRED_PIN, "emulate/fitq37-paired.cubin"),
        (["--exact", "--fuse-pairs", "cubin"], COMPAT_PAIRED_PIN, "emulate/fitq37-compat-paired.cubin"),
    ):
        r = subprocess.run(
            ["./qmodel-run", *flags],
            capture_output=True,
            env={**os.environ, "LD_LIBRARY_PATH": "emulate"},
        )
        insist(r.returncode == 0 and hashlib.sha256(r.stdout).hexdigest() == pin, flags, r.returncode, r.stderr)
        insist(r.stdout == Path(path).read_bytes(), flags, "differs from emulate cubin")
    print(f"paired images: default ({PAIRED_PIN[:12]}...) and compat ({COMPAT_PAIRED_PIN[:12]}...) match pinned 20-kernel cubins")


def check_admission(files):
    bad = [
        ["--unchecked", "--shared-workspace", "trace", *files, "7"],
        ["--shared-workspace", "--unchecked", "trace", *files, "7"],
        ["--shared-workspace", "--shared-workspace", "check", *files[:2]],
        ["--unchecked", "--fuse-pairs", "trace", *files, "7"],
        ["--fuse-pairs", "--unchecked", "trace", *files, "7"],
        ["--fuse-pairs", "--fuse-pairs", "trace", *files, "7"],
        ["--fuse-pairs", "--shared-workspace", "--unchecked", "trace", *files, "7"],
        ["--fuse-pairs", "matrix", *files[1:], "lm_head"],
        ["--shared-workspace", "cubin"],
        ["--group-experts", "check", *files[:2]],
        ["--unchecked", "--shared-workspace", "serve", *files],
        ["--unchecked", "--fuse-pairs", "serve", *files],
    ]
    for args in bad:
        card(*args, want=2)
    print(f"shared-ws/paired admission: {len(bad)} invalid invocations refused with exit 2 and 0 driver calls")


def check_published_savings():
    base = card("check", "published/config.json", "published/layout.txt").out.decode()
    insist("bytes a die 12243672384 12243672384, largest half 303080320" in base, base)
    ws_def = card("--shared-workspace", "check", "published/config.json", "published/layout.txt").out.decode()
    insist("bytes a die 11521393472 11521393472, largest half 302530944" in ws_def, ws_def)
    ws_fit = card("--bank", PUBLISHED_VRAM, "--shared-workspace", "check", "published/config.json", "published/layout.txt").out.decode()
    insist("holds all of it" in ws_fit and "bytes a die 11521393472 11521393472" in ws_fit, ws_fit)
    ws_bytes = int(re.search(r"workspace a die (\d+)", ws_fit)[1])
    bank_need = int(re.search(r"bank a die (\d+),", ws_fit)[1])
    insist(bank_need < PUBLISHED_VRAM, bank_need, PUBLISHED_VRAM)
    spare_mib = (PUBLISHED_VRAM - bank_need) / (1024 * 1024)
    pair_fit = card("--bank", PUBLISHED_VRAM, "--shared-workspace", "--fuse-pairs", "--group-experts", "check",
                    "published/config.json", "published/layout.txt").out.decode()
    insist("holds all of it" in pair_fit, pair_fit)
    pair_bank = int(re.search(r"bank a die (\d+),", pair_fit)[1])
    print(f"published shared-ws: weights 12243672384 -> 11521393472 (-{12243672384 - 11521393472} B/die), "
          f"workspace {ws_bytes} B, bank {bank_need} B ({spare_mib:.1f} MiB/die spare in 11441 MiB); "
          f"paired+grouped bank {pair_bank} B")


def check_shared_ws_tight_bank(files):
    full_info = card("check", *files[:2]).out.decode()
    ws_info = card("--shared-workspace", "check", *files[:2]).out.decode()
    full_bank = 16 + max(map(int, re.search(r"bytes a die (\d+) (\d+)", full_info).groups()))
    ws_wbytes = max(map(int, re.search(r"bytes a die (\d+) (\d+)", ws_info).groups()))
    ws_bytes = int(re.search(r"workspace a die (\d+)", ws_info)[1])
    ws_bank = 16 + ws_bytes + ws_wbytes
    insist(ws_bank < full_bank, ws_bank, full_bank)

    runs = ["7,15,3", "9"]
    want = scalar("trace", *files, *runs)
    r_full_tight = card("--bank", ws_bank, "trace", *files, *runs)
    r_ws_tight = card("--bank", ws_bank, "--shared-workspace", "trace", *files, *runs)
    insist(r_full_tight.out == want and r_ws_tight.out == want, "tight bank changed output")
    insist(r_ws_tight.work[3] == 0 and r_full_tight.work[3] > 0, r_ws_tight.work, r_full_tight.work)
    r_ws_grp = card("--shared-workspace", "--group-experts", "trace", *files, *runs)
    insist(r_ws_grp.out == want, "shared-ws + group-experts changed output")
    print(f"shared-ws tight bank ({ws_bank} B < {full_bank} B): per-part displaced {r_full_tight.work[3]}, "
          f"shared-ws displaced {r_ws_tight.work[3]}, bitwise identical (incl. --group-experts)")


def check_paired_modes(files, tensors, vocab=256):
    # Even (4) and odd (3) token prompts prove both full pairing and odd-tail single fallback.
    for exact in (False, True):
        mode = ["--exact"] if exact else []
        tag = "exact" if exact else "default"
        pair_in = "fitq_compat_input2" if exact else "fitq_input2"
        pair_proj = "fitq_compat_project2_" if exact else "fitq_project2_"
        ref_cmd = "compat" if exact else "trace"

        for label, runs in (("even4", ["7,15,3,9"]), ("odd3", ["7,15,3"]), ("multi", ["7,15,3,9", "4"])):
            want = scalar(ref_cmd, *files, *runs)
            ser = card(*mode, "trace", *files, *runs)
            par = card(*mode, "--fuse-pairs", "trace", *files, *runs)
            insist(par.out == ser.out == want, tag, label, "output mismatch")
            insist(par.work[0] == ser.work[0] and par.work[1] == ser.work[1], tag, label, par.work, ser.work)
            n_pair_in = sum(1 for l in par.launches if l.func == pair_in)
            n_pair_proj = sum(1 for l in par.launches if l.func.startswith(pair_proj))
            insist(n_pair_in > 0 and n_pair_proj == n_pair_in, tag, label, n_pair_in, n_pair_proj)
            insist(len(par.launches) < len(ser.launches), tag, label, len(par.launches), len(ser.launches))
            if label == "even4":
                print(f"paired {tag} ({label}): {len(ser.launches)} -> {len(par.launches)} launches "
                      f"({n_pair_in} paired input + {n_pair_proj} paired proj), {len(want)} B bitwise identical")
            elif label == "odd3":
                print(f"paired {tag} ({label}): {len(ser.launches)} -> {len(par.launches)} launches "
                      f"({n_pair_in} paired input + {n_pair_proj} paired proj), {len(want)} B bitwise identical")

        # Combined with --group-experts and --parallel-replay.
        want = scalar(ref_cmd, *files, "7,15,3,9")
        r_grp = card(*mode, "--fuse-pairs", "--group-experts", "trace", *files, "7,15,3,9")
        r_pr = card(*mode, "--fuse-pairs", "--parallel-replay", "trace", *files, "7,15,3,9", env={"BLOOD_THREADS": "2"})
        insist(r_grp.out == want and r_pr.out == want, tag, "group/parallel combo mismatch")

        # Flip vector 0 and vector 1 on BOTH die 0 and die 1 of a paired projection launch, plus input2 launch!
        base = card(*mode, "--fuse-pairs", "trace", *files, "7,15,3,9")
        first_p2_d0 = next(l for l in base.launches if l.func.startswith(pair_proj) and l.die == 0)
        first_p2_d1 = next(l for l in base.launches if l.func.startswith(pair_proj) and l.die == 1)
        for l in (first_p2_d0, first_p2_d1):
            for word in (0, l.stored // 2):
                rf = card(*mode, "--fuse-pairs", "trace", *files, "7,15,3,9", want=1, env={"FAKE_CUDA_FLIP": f"{l.number} {word} 0"})
                insist(b"Mismatch" in rf.err and "flipped bit" in rf.log, tag, l, word, rf.err)
        first_i2_d0 = next(l for l in base.launches if l.func == pair_in and l.die == 0)
        first_i2_d1 = next(l for l in base.launches if l.func == pair_in and l.die == 1)
        # Paired input scratch layout has stride inputs + 128 (= grid * 128 + 128). Flip mantissa MSB so it stays finite and cannot round away.
        for l in (first_i2_d0, first_i2_d1):
            stride = l.grid * 128 + 128
            rf = card(*mode, "--fuse-pairs", "trace", *files, "7,15,3,9", want=1, env={"FAKE_CUDA_FLIP": f"{l.number} 3 22"})
            insist(b"Mismatch" in rf.err and "flipped bit" in rf.log, tag, l, 3, rf.err)
            rf2 = card(*mode, "--fuse-pairs", "trace", *files, "7,15,3,9", want=1, env={"FAKE_CUDA_FLIP": f"{l.number} {stride + 3} 22"})
            insist(b"Mismatch" in rf2.err and "flipped bit" in rf2.log, tag, l, stride + 3, rf2.err)
        print(f"paired {tag} faults: flips in vec 0 & vec 1 on both dies (proj2 and input2) withheld output (exit 1)")

    # generate with --fuse-pairs matches single-vector generate bitwise.
    g_ser = card("generate", *files, "7,15,3,9", 6, 13, "0.85", "0.92")
    g_pair = card("--fuse-pairs", "generate", *files, "7,15,3,9", 6, 13, "0.85", "0.92")
    insist(g_pair.out == g_ser.out, "paired generate mismatch")

    # Resident serve with --fuse-pairs (default and --exact).
    ref = scalar_serve(files)
    s_def = ServeSession(["--fuse-pairs", "serve", *files])
    insist(s_def.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    for line, cmd, pos in (
        ("PROMPT 7 15 3 9", "PROMPT", 4),
        ("STEP 11", "STEP", 5),
        ("CLEAR", "CLEAR", 0),
        ("FIRST 7 15", "FIRST", 2),
        ("PUSH 3", "PUSH", 3),
        ("MORE 9", "MORE", 4),
        ("STEP 11", "STEP", 5),
    ):
        assert_replies_bitwise(s_def.send(line), scalar_ask(ref, line), cmd, pos, vocab)
    s_def.write_raw(b"QUIT\n")
    rc, rest, err, log, launches, _ = s_def.finish()
    ref.stdin.write(b"QUIT\n")
    ref.stdin.flush()
    ref.wait(30)
    insist(rc == 0 and rest == b"" and CLEAN in log, rc, err)
    insist(any(fn == "fitq_input2" for _, _, fn, *_ in launches), "serve did not use paired kernels")

    want_c = compat_top(files, ["7,15,3,9", "11"], vocab)
    s_ex = ServeSession(["--exact", "--fuse-pairs", "serve", *files])
    insist(s_ex.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    assert_top_matches_compat(s_ex.send("PROMPT 7 15 3 9"), "PROMPT", 4, vocab, want_c[0])
    assert_top_matches_compat(s_ex.send("STEP 11"), "STEP", 5, vocab, want_c[1])
    s_ex.write_raw(b"QUIT\n")
    rc_e, rest_e, err_e, log_e, launches_e, _ = s_ex.finish()
    insist(rc_e == 0 and rest_e == b"" and CLEAN in log_e, rc_e, err_e)
    insist(any(fn == "fitq_compat_input2" for _, _, fn, *_ in launches_e), "exact serve did not use compat paired kernels")
    print("paired serve: default & exact PROMPT/FIRST/PUSH/MORE/STEP/CLEAR matched bitwise using 2-vector kernels")


def main():
    mixed = [Path("mixed/config.json"), Path("mixed/index"), Path("mixed")]
    tensors = len(mixed[1].read_text().splitlines()) - 1
    check_images()
    check_admission(mixed)
    check_published_savings()
    check_shared_ws_tight_bank(mixed)
    check_paired_modes(mixed, tensors)
    print("ok pairs: all shared-workspace and paired-launch checks passed")


if __name__ == "__main__":
    main()
