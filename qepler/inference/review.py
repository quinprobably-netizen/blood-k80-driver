"""Collect a fixed model trial. All admission checks run locally, before the desktop lock."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
# Preserve the Camp 2 guard's one-hour limit, including its 20 s supervision margin.
# Checkpoint verification runs before the sensor starts.
LIMITS = dict(probe_seconds=3580, vacate_seconds=30, total_seconds=4200)
TRACE = '5c1bf60585ac50c4991e6891f4dc38db179a906a6eeb21b37724db4bb611db6a'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def evidence(plan, beside, state, runner, pins):
    """Require a clean real vector receipt for this board on this boot, and the tested model binary."""
    need(plan['run_id'].startswith('qepler-inference-'), 'use a new qepler-inference- name')
    identity = plan['vectors']
    need(re.fullmatch('qepler-vectors-[0-9]+', identity), 'a vector trial name is required')
    receipt = (state / identity / 'receipt.json').read_bytes()
    prior = json.loads(receipt)
    result = prior['result']
    need(prior['run_id'] == identity and prior['outcome'] == result['outcome'] == 'passed'
         and prior['job_sha256'] == result['job_sha256'] and not prior['errors'] and not result['errors']
         and result['launched'] and result['probe_exit'] == 0 and result['health_unconfirmed'] is False,
         'no successful vector pilot with clean postflight')
    runner.check_line(result['stdout'].encode('ascii'), pins['output_sha256'])
    for key in ('boot_id', 'driver', 'dies'):
        need(plan[key] == result['after'][key], f'{key} changed since vector pilot')
    # The approval also binds the exact receipt, proof and files used here.
    offline = (beside / plan['offline_run']).read_bytes()
    binary = (beside / plan['bundle'] / 'qmodel-bullseye').read_bytes()
    lines = offline.decode().splitlines()
    image = pins['bundle']['qepler.cubin']
    release = f'ok: Debian 11 release, sha256 {sha(binary)}'
    need(sum(line.startswith('ok: Debian 11 release, sha256 ') for line in lines) == 1
         and lines.count(f'{image}  fitq37.cubin') == 1 and release in lines
         and lines.count(f'{sha(binary)}  qmodel-bullseye') == 1
         and not any(line.startswith(('FAIL', 'Traceback')) for line in lines),
         'missing or mixed Debian 11 release gate for qmodel')
    lines = lines[lines.index(release)+1:]
    need(f'10472 launches, 33812480 trace bytes, SHA-256 {TRACE}' in lines
         and 'PASS: emulated dual-die scores and caches match the saved scalar Blood trace' in lines,
         'no full synthetic trace')
    need(lines.count('PASS: progress recorded 2618 projections and 7967744 checked rows') == 1,
         'no progress proof from the full synthetic trace')
    return dict(receipt=sha(receipt), offline=sha(offline)), binary


def files(model, binary):
    uploaded = {'host/answer.py': (HERE / 'answer.py').read_bytes(), 'dist/k80': binary,
                'host/progress.py': (HERE.parent / 'model/progress.py').read_bytes()}
    for name, digest in model.PINS.items():
        root = HERE if name == 'weights.sha256' else HERE.parent.parent / 'layer2/engine/published'
        data = (root / name).read_bytes()
        need(sha(data) == digest, f'unexpected {name}')
        uploaded['dist/' + name] = data
    return uploaded
