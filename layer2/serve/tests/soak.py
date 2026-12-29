"""Servers with random clients and one fault each, at a random moment. Started by check.sh --soak SECONDS [SEED].

Every other test brings about a moment that somebody had thought of. This one looks for the rest. It has found that a server could go on after
SIGTERM, because another thread got the signal. A seed gives the same clients and the same fault again, but not the same timing.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

from bench import REAL, Bench, Watched, child_of, until
from test_server import Served

PROMPTS = ["Say hello.", "Say it again.", "Count to ten.", "Name a colour."]
Asked = collections.namedtuple("Asked", "began ended kind status data")


class Double(Bench):
    """With double.py for a supervisor."""
    faults = ("stopped", "killed", "freeze", "revoke", "breach", "gone", "chatter", "shut", "wild", "future")
    # Seconds until a fault has to be seen, for a worker that closes by itself meanwhile. Before that its lease was good to the end.
    # Then seconds until nothing gets out any more. A lease is bad once it is 0.48 old, and a machine with much to do needs the rest.
    times = {None: (0.1, 0.4), "freeze": (0.7, 0.85), "stopped": (0.1, 0.85), "shut": (0.1, 1.6), "guard away": (0.1, 1.9)}

    def strike(self, name):
        if name in ("stopped", "killed"):
            os.kill(child_of(self.guard_pid, "double.py"), signal.SIGSTOP if name == "stopped" else signal.SIGKILL)
        else:
            self.order(name)

    def hit(self, server, fault):
        """When it happened, or None if nothing did that would be a fault."""
        try:
            self.guard_pid = child_of(server.pid, "guard.py")
            now = time.monotonic()
            match fault:
                case "none":
                    return None
                case "guard ended":
                    os.kill(self.guard_pid, signal.SIGTERM)
                    return None
                case "guard killed":
                    os.kill(self.guard_pid, signal.SIGKILL)
                case "guard away":
                    os.kill(self.guard_pid, signal.SIGSTOP)
                    time.sleep(0.8)
                    os.kill(self.guard_pid, signal.SIGCONT)
                    return now
                case "worker killed":
                    os.kill(child_of(self.guard_pid, "scripted.py"), signal.SIGKILL)
                case _:
                    self.strike(fault)
        except (AssertionError, OSError, ValueError):
            return None  # there was nobody, because nobody had asked for a while
        return time.monotonic()

    def client(self, port, r, stop, asked):
        while not stop.is_set():
            kind = r.choice(("whole", "whole", "streamed", "left", "health"))
            body = {"messages": [{"role": "user", "content": r.choice(PROMPTS)}], "temperature": 0, "reasoning_effort": "none", "max_tokens": r.choice((1, 1, 2, 5)),
                    "stream": kind in ("streamed", "left")}
            began, status, data = time.monotonic(), None, b""
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                if kind == "health":
                    c.request("GET", "/health")
                else:
                    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                with c.getresponse() as answer:  # which would keep a closed connection open
                    status = answer.status
                    data = answer.read(40 if kind == "left" and status == 200 else None)  # all of a refusal, because judge() reads it
            except (OSError, http.client.HTTPException) as e:
                data = repr(e).encode()
            finally:
                c.close()
            asked.append(Asked(began, time.monotonic(), kind, status, data))
            time.sleep(r.choice((0, 0.001, 0.01, 0.05, 0.25)))

    def once(self, r):
        """One server from its start to its end. Returns what its clients asked."""
        fault = r.choice(("none", "guard ended", "guard killed", "guard away", "worker killed", *self.faults))
        self.limits.update(release=0.5, idle=r.choice((60, 60, 0.3)))
        self.supervisor["warm"] = r.choice((0.02, 0.1))
        self.worker.update(load=r.choice((0, 0.1)), quit=r.choice(("", "", "slow 0.3", "slow 1.2")), tokens=[r.choice((65, 66, 67, 68, 2)) for _ in range(7)],
                           trouble={str(n): f"late {r.choice((0.01, 0.1, 0.4))}" for n in range(200) if r.random() < 0.2})
        s, stop, asked = Served(self, self.lay()), threading.Event(), []
        count = r.choice((1, 1, 2, 4))
        with ThreadPoolExecutor(count) as pool:
            try:
                clients = [pool.submit(self.client, s.port, random.Random(r.random()), stop, asked) for _ in range(count)]
                time.sleep(r.uniform(0.05, 1.5))
                struck = self.hit(s.process, fault)
                time.sleep(r.choice((0.1, 1.2, 2.6)))
                ending = time.monotonic()
                status = s.end()
            finally:
                stop.set()
        for client in clients:
            client.result()  # A client that crashed must fail the run even if other clients got answers.
        try:
            self.assertTrue(asked, "no client made a request")
            self.judge(fault, struck, ending, status, asked, s.words())
        except AssertionError as e:
            last = "\n".join(f"{a.began - (struck or ending):8.3f} {a.ended - (struck or ending):8.3f} {a.kind} {a.status} {a.data[-160:]}" for a in asked[-14:])
            raise AssertionError(f"{fault}, {len(clients)} clients, limits {self.limits}, worker {self.worker}, exit {status}, latch {self.latch()}\n"
                                 f"{s.words()[-1500:]}\n{last}\n{e}") from None
        return asked

    def judge(self, fault, struck, ending, status, asked, words):
        """What has to hold whatever happens."""
        starts, quits, ends = (self.log(event) for event in ("start", "quit", "end"))
        self.assertNotIn("Traceback", words)
        try:
            until(lambda: not self.left(), 1)
        except AssertionError:
            self.fail(f"somebody is left: {self.left()}")
        for a in asked:
            said = a.data[-300:]
            self.assertLess(a.ended - a.began, 12, said)
            if a.ended < ending:
                self.assertIn(a.status, (200, 429) if fault == "none" else (200, 429, 503), said)
            if a.status == 429 and b"being closed" not in a.data:
                # Whoever leaves is still in until the present operation has ended, which takes 0.4 s at most here.
                self.assertTrue(any(b is not a and b.kind != "health" and b.began < a.ended and a.began < b.ended + 0.7 * (b.kind == "left") for b in asked), "429 without another request")
            if a.status == 200 and a.kind == "whole":
                self.assertIn(json.loads(a.data)["choices"][0]["finish_reason"], ("stop", "length"))
            if a.status == 200 and a.kind == "streamed":
                *events, last = [json.loads(e[6:]) if e != "data: [DONE]" else None for e in a.data.decode().split("\n\n") if e]
                finished = any(c["finish_reason"] for e in events for c in e["choices"])
                self.assertEqual((last is None, finished), (True, True) if "error" not in (last or {}) else (False, False), said)
        for one, other in zip(starts, starts[1:]):
            self.assertTrue(any(one["at"] < e["at"] <= other["at"] for e in ends), "two workers at once")
        if struck is None:
            self.assertEqual((self.latch()["state"], status), ("armed", 0))
            return
        seen, over = self.times.get(fault, self.times[None])
        met = any(w["at"] < struck and not any(w["at"] < q["at"] < struck for q in quits) for w in starts)
        if met and not any(struck < e["at"] < struck + seen for e in ends):
            self.assertEqual((self.latch()["state"], status), ("running" if fault == "guard killed" else "tripped", 1))
            self.assertEqual([a for a in asked if a.status == 200 and a.kind != "health" and a.began > struck + over], [], "an answer after the fault")
            self.assertEqual([o for o in self.log("operation") if o["at"] > struck + over], [], "an operation after the fault")
            self.assertEqual([w for w in starts if w["at"] > struck], [], "another worker after the fault")

    def left(self):
        """Every program of this server has its folder in the command line."""
        found = []
        for file in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                found += [c for c in [file.read_bytes()] if os.fsencode(self.at) in c]
            except OSError:
                continue  # it has just ended
        return found


SUPERVISORS = [Double]
if REAL:
    class Real(Watched, Double):
        """With k80-supervisor on a synthetic board."""
        faults = ("stopped", "killed", "reader stopped", "driver hangs", "driver gone", "another die", "temperature", "power", "power_cap", "ecc", "retired_pages",
                  "pcie_errors", "kernel_log")
        times = {**Double.times, None: (0.3, 0.6), "reader stopped": (0.7, 0.85), "driver hangs": (0.7, 0.85)}

    SUPERVISORS.append(Real)


def main(seconds, first=0):
    try:
        seconds, first = float(seconds), int(first)
    except ValueError:
        sys.exit("usage: --soak SECONDS [INTEGER_SEED]")
    if not math.isfinite(seconds) or seconds <= 0:
        sys.exit("--soak needs a positive finite number of seconds")
    end, seed, bad, statuses = time.monotonic() + seconds, first, 0, collections.Counter()
    while seed == first or time.monotonic() < end:
        r = random.Random(seed)
        case = r.choice(SUPERVISORS)("once")
        try:
            case.setUp()
            statuses.update(a.status for a in case.once(r))
        except Exception as e:
            bad += 1
            print(f"seed {seed}, {type(case).__name__}: {type(e).__name__}: {e}\n", flush=True)
        case.doCleanups()
        seed += 1
    print(f"{seed - first} servers from seed {first} on, {statuses.total()} requests, {dict(statuses)}. {bad} broke a rule")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
