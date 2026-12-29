"""Offline stand-in for HostPolicy's status socket. Only bind inside box.sh."""
import contextlib
import json
import os
import socket
import tempfile
import threading


def status(**fields):
    gpu = dict(guard_stop=None, policy_ok=True, monitored=True, cap_verified=True, cap_accepted=True,
               thermal_cap_lowered=False, power_limits_w=[103, 117], app_clock_mhz=562)
    gpu.update(fields)
    data = {"thermal": {"fan_rpm": 600}, "gpu": gpu, "services": []}
    return (json.dumps({"ok": True, "message": "ok", "data": data}) + "\n").encode()


@contextlib.contextmanager
def serve(replies=()):
    """One response per request, then healthy replies. None holds the connection open."""
    requests = []
    stopped = threading.Event()

    def handle():
        while not stopped.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(1)
                try:
                    with conn.makefile("rb") as stream:
                        request = stream.readline(64)
                    requests.append(request)
                    if request != b'{"cmd":"status"}\n':
                        continue
                    reply = replies[len(requests) - 1] if len(requests) <= len(replies) else status()
                    if reply is None:
                        stopped.wait(2)
                    elif isinstance(reply, tuple):
                        for part in reply:
                            conn.sendall(part)
                            stopped.wait(0.05)
                    else:
                        conn.sendall(reply)
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    pass

    with tempfile.TemporaryDirectory(dir=os.getcwd()) as root, socket.socket(socket.AF_UNIX) as listener:
        listener.bind(f"{root}/ctl.sock")
        listener.listen(4)
        listener.settimeout(0.05)
        worker = threading.Thread(target=handle)
        worker.start()
        try:
            yield root, requests
        finally:
            stopped.set()
            worker.join()
