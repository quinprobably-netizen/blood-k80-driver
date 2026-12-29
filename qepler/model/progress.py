"""What a run of qmodel was doing, from the file that it keeps with --progress PATH. README.md describes the fields.

    python3 -IB progress.py PATH [--now]

prints the newest whole record as JSON. --now is for a run that still goes on: it counts the time until this moment.
Another program calls read(). Everything here works with Python 3.9 and without a module of its own on disk.
"""
import json
import struct
import sys
import time

SCHEMA = 'qmodel-progress-1'
# The rest is what Meter.write in progress.blood writes, in its order.
MAGIC = int.from_bytes(b'qmodelP1', 'little')
PHASES = ('load', 'compile', 'open', 'host', 'check', 'place', 'read', 'order', 'upload', 'project', 'replay', 'close', 'write')
FORMATS = ('fq1p5', 'fq1p75', 'fq2', 'fq2p5', 'fq4', 'fq4p5', 'fq5', 'fq5p5', 'fq6')
SLOT, OWN_ROWS = 4096, 64
WORDS = 7 + 2 * 12 + 8 + 4 * len(PHASES) + 5 * (OWN_ROWS + 1) + 1


def read(data, now=None):
    """The newest whole record as a dictionary for JSON. ValueError if there is none.

    `now` is time.monotonic() on the same machine when the run was last seen going on. Without it nobody can tell how long
    the work in flight has taken since the last record. It does not matter after a run that wrote its exit status.
    """
    if len(data) != 2 * SLOT:
        raise ValueError(f'{len(data)} bytes are no progress file')
    records = [r for r in (whole(data[at:at + 8 * WORDS]) for at in (0, SLOT)) if r]
    if not records:
        raise ValueError('no whole record')
    return describe(max(records, key=lambda r: r[1]), now)


def whole(data):
    """The words of a record, or None if it was never finished."""
    words = struct.unpack(f'<{WORDS}Q', data)
    return words if words[0] == MAGIC and words[-1] == checksum(words[:-1]) else None


def checksum(words):
    total = 0
    for word in words:
        mixed = total ^ word
        total = ((mixed << 27) % 2 ** 64 | mixed >> 37) * 0x9e3779b97f4a7c15 % 2 ** 64
    return total


def describe(words, now):
    rest = iter(words)

    def take(count):
        return [next(rest) for _ in range(count)]

    def seconds(ns):
        return round(ns / 1e9, 6)

    _, number, began, written, since, ended, layers = take(7)
    in_flight, stopped = spot(take(12), layers), spot(take(12), layers)
    names = 'stages', 'projections', 'planned', 'rows_compared', 'loaded', 'displaced', 'loaded_bytes', 'pace'
    progress = dict(zip(names, take(8)))
    progress['pace'] = progress['pace'] or None
    phases = {}
    for name in PHASES:
        visits, wall, cpu, faults = take(4)
        phases[name] = {'n': visits, 's': seconds(wall), 'cpu_s': seconds(cpu), 'major_faults': faults}
    rows = [take(5) for _ in range(OWN_ROWS + 1)]
    # The rows of the layers there are, then the output head.
    used = [*enumerate(rows[:min(layers, OWN_ROWS)]), (layers, rows[-1])] if layers else []
    if not (began <= since <= written and in_flight and ended <= 256):
        raise ValueError('a record that no run writes')
    until = written
    if ended:
        in_flight = None
    else:
        if now is not None:
            until = max(written, int(now * 1e9))
        in_flight['for_s'] = None if now is None else seconds(until - since)
    return {
        'schema': SCHEMA, 'records': number, 'elapsed_s': seconds(until - began), 'exit': ended - 1 if ended else None,
        'in_flight': in_flight, 'stopped_in': stopped, 'progress': progress, 'phases': phases,
        'layers': [{'layer': layer, 'projections': n, 'host_s': seconds(host), 'load_s': seconds(load), 'project_s': seconds(project),
                    'replay_s': seconds(replay)} for layer, (n, host, load, project, replay) in used]}


def spot(values, layers):
    """Work in flight. Numbers in the file start at 1 so that 0 is none, and a call counts from 1 here as well."""
    phase, layer, stage, call, calls, matrix, rows, inputs, form, die, done, of = values
    if phase > len(PHASES) or layer > layers + 1 or stage > 5 or call > calls or form > len(FORMATS) or die > 2 or done > of:
        raise ValueError('a record that no run writes')
    if not phase:
        return None
    return {'phase': PHASES[phase - 1], 'layer': layer - 1 if layer else None, 'stage': stage if layer else None, 'call': call or None,
            'calls': calls or None, 'matrix': matrix - 1 if matrix else None, 'rows': rows or None, 'inputs': inputs or None,
            'format': FORMATS[form - 1] if form else None, 'die': die - 1 if die else None, 'done': done if of else None, 'of': of or None}


def main():
    path, *rest = sys.argv[1:] or [None]
    if path is None or rest not in ([], ['--now']):
        sys.exit('usage: progress.py PATH [--now]')
    for left in reversed(range(20)):
        with open(path, 'rb') as file:
            data = file.read(2 * SLOT + 1)
        try:
            row = read(data, time.monotonic() if rest else None)
            break
        except ValueError as why:
            # A run that goes on can be caught while it writes both.
            if not left:
                sys.exit(f'{path}: {why}')
            time.sleep(0.01)
    print(json.dumps(row, indent=1))


if __name__ == '__main__':
    main()
