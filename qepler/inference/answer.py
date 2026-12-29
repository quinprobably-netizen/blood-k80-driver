"""The fixed CPU reference and receipt for the first real-weight inference trial.

No driver imports. The trace stays in the process that ran qmodel on the model host.
Only a compact answer crosses back to the desktop.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import struct


# fitq-generate-v1/run/cpu-golden.json, reference CPU run. Same six-token prompt and
# first-token criterion as fitq-generate-v1/generate.py smoke().
PROMPT = '1,2599,9056,1398,10188,1460'
TOKEN, SCORE = 13125, 18.2118282
VOCAB = 262144
TRACE_BYTES = 4 * (VOCAB + 32 * (24 * 128 * 64 + 3 * 16896) + 8 * 640 * 6)
# 872 packed products per token, 2481152 rows, plus one output projection.
PRODUCTS, ROWS = 6 * 872 + 1, 6 * 2481152 + VOCAB
ARGS = ['./k80', '--progress', '../progress', '--bank', '335544320', 'trace', 'config.json', 'layout.txt', '../..', PROMPT]
PINS = {
    'weights.sha256': '01285aef61fe5974bc559073c5517144ad23a6d203adbef19125535fb81cd8b6',
    'config.json': '57f50b581f6effb1c833ead813d96c0d3de614444b5abbc03a3ad108c2efca04',
    'layout.txt': '8e9a41b70799e1eb3cc11b68ed90f2d1e54d3a087ca1a7c4b187d1721ac20b92',
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_weights(root, manifest):
    """Compare the seven text shards to the original transfer, before driver use."""
    require(hashlib.sha256(manifest).hexdigest() == PINS['weights.sha256'], 'different checkpoint manifest')
    for line in manifest.decode('ascii').splitlines():
        expected, name = line.split()
        digest = hashlib.sha256()
        with (Path(root) / name).open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                digest.update(chunk)
        require(digest.hexdigest() == expected, f'{name} differs from the transferred checkpoint')


def receipt(trace, stderr):
    require(len(trace) == TRACE_BYTES, f'trace has {len(trace)} bytes, expected {TRACE_BYTES}')
    work = re.fullmatch(rb'qmodel: (\d+) projections, (\d+) rows compared, (\d+) matrices loaded, (\d+) displaced\n', stderr)
    require(work, f'unexpected model status {stderr[:400]!r}')
    projections, rows, loaded, displaced = map(int, work.groups())
    scores = struct.unpack_from(f'<{VOCAB}f', trace)
    require(all(map(math.isfinite, scores)), 'nonfinite score')
    first = max(range(VOCAB), key=scores.__getitem__)
    row = dict(prompt=PROMPT, token=first, score=scores[first], projections=projections,
               rows=rows, loaded=loaded, displaced=displaced, trace_sha256=hashlib.sha256(trace).hexdigest())
    validate(row)
    return (json.dumps(row, allow_nan=False) + '\n').encode('ascii')


def validate(row):
    require(isinstance(row, dict) and set(row) == {
        'prompt', 'token', 'score', 'projections', 'rows', 'loaded', 'displaced', 'trace_sha256'
    }, 'unexpected model result fields')
    require(row['prompt'] == PROMPT, 'different prompt')
    require(all(type(row[k]) is int for k in ('token', 'projections', 'rows', 'loaded', 'displaced')), 'invalid counts')
    require(row['projections'] == PRODUCTS and row['rows'] == ROWS, 'incomplete projection checks')
    require(0 < row['displaced'] < row['loaded'] <= PRODUCTS, 'invalid placement counts')
    require(re.fullmatch('[a-f0-9]{64}', row['trace_sha256']), 'invalid trace digest')
    require(row['token'] == TOKEN and type(row['score']) is float and abs(row['score'] - SCORE) < 0.35,
            f"CPU expected {TOKEN} at {SCORE}, got {row['token']} at {row['score']}")
