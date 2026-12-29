#!/usr/bin/python3 -IB
"""Starts the simulated fitq-run as the guard's worker. The JSON file beside this one has the paths and the faults.

The card is a process of its own (engine/simulator/device.py). It is started first, and then this process becomes fitq-run, so
that the guard sees the worker's own exit status. The card has a process group of its own, because the guard kills the worker's. It ends
with its socket and writes its record to a file.
"""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

orders = json.loads(Path(__file__).with_suffix(".json").read_text())
ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
environment = {**os.environ, "PATH": "/usr/bin", "FAKE_DRM_REPORT": "1", **orders.get("environment", {})}
with open(orders["record"], "wb") as record:
    subprocess.Popen([sys.executable, "-IB", orders["device"], "--serve", str(ours.fileno())], pass_fds=[ours.fileno()], env=environment,
                     stdin=subprocess.DEVNULL, stdout=record, process_group=0)
ours.close()
os.set_inheritable(theirs.fileno(), True)
os.execve(orders["binary"], [orders["binary"], *sys.argv[1:]], {**environment, "FITQ_TEST_FD": str(theirs.fileno())})
