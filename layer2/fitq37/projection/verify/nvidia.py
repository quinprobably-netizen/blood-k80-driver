"""Runs NVIDIA's own kernels for the same job on machine.py, with one warp a block, and keeps digests of what they give.

  nvidia.py LISTING CUBIN > nvidia.tsv        both of the v4c image, sha256 a77f868d... and 33f7868e...
"""
import hashlib
import struct
import sys

import decode
import jobs
import machine

IMAGE = "a77f868dc6b5727e68828c4fffc01f98f9842cddd477c8fd82a0c3f7d9ae1ef3"
# code, rows, inputs, mask, spread of the exponents
JOBS = [(c, *rest) for c in jobs.WORDS for rest in (
    (128, 128, False, 0), (256, 256, True, 0), (384, 128, True, 20), (128, 4224, False, 3), (128, 640, True, 40))]


def digest(words):
    return hashlib.sha256(jobs.pack(words)).hexdigest()


def job(key):
    code, rows, inputs, mask, spread = key
    return jobs.Job(code, rows, inputs, "nvidia", mask=mask, spread=spread)


def constants(image):
    """Name of a kernel -> its second constant bank."""
    at, = struct.unpack_from("<Q", image, 0x28)
    count, names = struct.unpack_from("<HH", image, 0x3C)
    table = [struct.unpack_from("<IIQQQQIIQQ", image, at + 64 * n) for n in range(count)]
    out = {}
    for s in table:
        start = table[names][4] + s[0]
        name = image[start:image.index(0, start)].decode()
        if name.startswith(".nv.constant2."):
            out[name[14:]] = struct.unpack_from(f"<{s[5] // 4}I", image, s[4])
    return out


def main(listing, cubin):
    image = open(cubin, "rb").read()
    if hashlib.sha256(image).hexdigest() != IMAGE:
        raise SystemExit("not the v4c image")
    code, bank2 = decode.listing(listing), constants(image)

    def run(name, j, scratch=None):
        return jobs.run(machine.Program([(at, text) for at, text, _, _ in code[name]]), name, j, scratch, bank2=bank2.get(name, ()))
    print("# What NVIDIA's compiled kernels give for the jobs of nvidia.py on machine.py: digests of all FP32 words.")
    print("# code\trows\tinputs\tmask\tspread\tfitq_input\tfitq_project")
    for key in JOBS:
        j = job(key)
        scratch = run("fitq_input", j)
        print(*key[:3], int(key[3]), key[4], digest(scratch), digest(run(f"fitq_project_{j.code}", j, scratch)), sep="\t", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
