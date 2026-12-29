"""Offline forced-continuation job through the guarded worker, not an HTTP or hardware benchmark."""
import time

import session
import settings


def run(path, prompt, continuation):
    """Return scores and elapsed wall times only after the whole session finishes cleanly.

    Use one fresh session so a cached prefix cannot skip any timed work. Startup and
    shutdown are outside the timing window. The prompt and every STEP include IPC.
    """
    s = settings.load(path)  # No native acknowledgement: scalar or simulated only.
    if s.mode not in ("scalar", "simulated"):
        raise ValueError("forced job requires an offline worker")
    if not prompt or not continuation or len(prompt) + len(continuation) > s.context:
        raise ValueError("expected a prompt and forced tokens within the context")
    prompt, continuation = list(prompt), list(continuation)
    if any(type(t) is not int or not 0 <= t < s.vocabulary for seq in (prompt, continuation) for t in seq):
        raise ValueError("token outside the vocabulary")
    guard = session.Session(path, s)
    try:
        with guard.turn() as worker:
            start = time.monotonic_ns()
            known, first = worker.read(prompt)
            middle = time.monotonic_ns()
            if known or first is None:
                raise session.Unavailable("forced prefill was not fresh and complete")
            tops = [first]
            for token in continuation:
                tops.append(worker.step(token))
            end = time.monotonic_ns()
            if worker.fed != prompt + continuation or any(top is None for top in tops):
                raise session.Unavailable("incomplete forced continuation")
    finally:
        guard.close()
    if guard.trouble or guard.health()["last_session"].get("end") != "DONE":
        raise session.Unavailable("forced job had no clean shutdown")
    return dict(mode=s.mode, chunk=s.limits.chunk, read=len(prompt), write=len(continuation),
                read_s=(middle - start) / 1e9, write_s=(end - middle) / 1e9, tops=tops)
