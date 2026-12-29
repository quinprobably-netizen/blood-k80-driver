"""Create a fixed input and an independent CPU digest for the two-die projection gate."""
import hashlib
from pathlib import Path
import runpy
import struct
import subprocess
import sys

DEFAULT_DIGEST = "7720976e8c4e4a4df068b353fcfd7794064e30b2dbd403871db879ecb817885f"
EXACT_DIGEST = "ebeb0a424e98c4913c4deaab33e4b661766e9ff3ec4954d8f95643038a36d3ba"


def words(values):
    return struct.pack(f"<{len(values)}I", *values)


def reference(tool, folder, read, names, exact=False):
    digest = hashlib.sha256()
    checks = []
    input_name = "fitq_compat_input" if exact else "fitq_input"
    project_prefix = "fitq_compat_project_" if exact else "fitq_project_"
    want_digest = EXACT_DIGEST if exact else DEFAULT_DIGEST

    def invoke(kernel, data, expected):
        raw = subprocess.run([tool, "oracle", kernel], input=data, stdout=subprocess.PIPE, check=True).stdout
        if len(raw) != expected * 4:
            raise ValueError(f"{kernel}: expected {expected} words, got {len(raw)} bytes")
        return raw

    for name in names:
        meta, data = read(folder / f"{name}.txt")
        inputs = int(meta["n_in"])
        scratch = invoke(input_name, words([0, inputs, 0] + data["input_signs"] + data["x"]), inputs + 128)
        start = 0
        chunk = hashlib.sha256()
        for die in ("d0", "d1"):
            rows = int(meta[f"{die}.rows"])
            stop = start + rows
            header = [rows, inputs, int(meta["masked"])]
            payload = words(header + data[f"{die}.upload"] + data["scales"][start:stop]
                            + data["output_signs"][start // 32:stop // 32])
            payload += bytes(data["mask"][start:stop]) + scratch
            result = invoke(f"{project_prefix}{name}", payload, rows)
            digest.update(result)
            chunk.update(result)
            start = stop
        checks.append(chunk.hexdigest())
    # Compare each projection before scheduling another. The pinned aggregate
    # also catches any accidental change to the oracle or fixture ordering.
    if digest.hexdigest() != want_digest:
        raise ValueError(f"unexpected CPU reference: {digest.hexdigest()}")
    constants = ", ".join(f'"{value}"' for value in checks)
    Path("expected.blood").write_text(f"namespace probe\nconst CHECKS: [str; 9] = [{constants}]\n")
    return digest.hexdigest()


def prepare(exact=False):
    if exact:
        pin = Path("fitq37-compat.sha256").read_text().split()[0]
        got = hashlib.sha256(Path("out/qepler-compat.cubin").read_bytes()).hexdigest()
        if got != pin:
            raise ValueError(f"compat cubin is {got}, expected {pin}")
    else:
        check = runpy.run_path("verify/check.py")
        names = check["jobs"].KERNELS
        check["check_image"](names, Path("out/qepler.cubin").read_bytes())
        for name in names:
            code = check["code_of"](name)
            check["check_text"](name, code)
            check["check_structure"](name, code)
            check["check_waits"](name, code)
    folder = Path("verify/vectors")
    pack = runpy.run_path("pack.py")
    read = runpy.run_path("compare.py")["read"]
    vectors = pack["pack"](read, folder)
    if hashlib.sha256(vectors).hexdigest() != "15afe63a669387f7e5f67179b7507d39dfe4b71fbbd9712e0b72abea3e50865b":
        raise ValueError("fixture differs from Camp 2")
    Path("out/vectors.bin").write_bytes(vectors)
    return reference("./fitq37", folder, read, pack["NAMES"], exact=exact)


if __name__ == "__main__":
    print(prepare(exact="--exact" in sys.argv[1:]))
