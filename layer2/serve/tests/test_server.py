"""server.py over HTTP with the scripted worker. Listens on 127.0.0.1, so it belongs in the sandbox, which has its own."""
import ctypes
import http.client
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from bench import SERVE, Bench, alive, child_of, children, until

A = 40 + ord("A") - 31  # the tiny tokenizer: 37 markers, tab, newline, return, then ASCII from the space on
USER = [{"role": "user", "content": "hi"}]


def post(port, body, **heads):
    """The bytes of a request, for what http.client would put right by itself. None leaves a header out."""
    heads = {"Host": f"127.0.0.1:{port}", "Content_Type": "application/json", "Content_Length": len(body), **heads}
    lines = ["POST /v1/chat/completions HTTP/1.1", *(f"{k.replace('_', '-')}: {v}" for k, v in heads.items() if v is not None), "", ""]
    return "\r\n".join(lines).encode("latin-1") + body


def everything(c):
    """What comes until the server closes the connection."""
    return b"".join(iter(lambda: c.recv(65536), b""))


class Served:
    def __init__(self, test, path, *flags, wait=True, program=SERVE / "server.py"):
        self.test = test
        self.errors = open(test.at / "server.err", "ab+")
        self.process = subprocess.Popen([sys.executable, "-B", str(program), str(path), *flags], stderr=self.errors, stdout=subprocess.DEVNULL)
        test.addCleanup(self.stop)
        if not wait:
            return
        until(lambda: "http://" in self.words() or self.process.poll() is not None, 20)
        self.port = int(self.words().split("http://127.0.0.1:")[1].split()[0]) if self.process.poll() is None else None

    def words(self):
        return (self.test.at / "server.err").read_text(errors="replace")

    def stop(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        self.errors.close()

    def ask(self, body=None, path="/v1/chat/completions", method=None, **headers):
        """(status, body)"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)
        try:
            data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
            heads = {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}}
            c.request(method or ("GET" if body is None else "POST"), path, data, heads)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def chat(self, **body):
        status, data = self.ask({"messages": USER, "temperature": 0, "reasoning_effort": "none", **body})
        return status, json.loads(data)

    def stream(self, **body):
        """The events, parsed. [DONE] stays text."""
        status, data = self.ask({"messages": USER, "temperature": 0, "reasoning_effort": "none", "stream": True, **body})
        self.test.assertEqual(status, 200, data)
        events = data.decode().split("\n\n")
        self.test.assertEqual(events.pop(), "")
        self.test.assertTrue(all(e.startswith("data: ") for e in events))
        return [e[6:] if e == "data: [DONE]" else json.loads(e[6:]) for e in events]

    def end(self, number=signal.SIGTERM):
        self.process.send_signal(number)
        return self.process.wait(120)


class Http(Bench):
    def serve(self, *flags):
        return Served(self, self.lay(), *flags)

    def spell(self, text, end=True):
        self.worker["tokens"] = [A + ord(c) - ord("A") for c in text] + ([2] if end else [])

    def test_whole_and_streamed(self):
        self.spell("HELLO")
        s = self.serve()
        status, row = s.chat(seed=4)
        self.assertEqual(status, 200, row)
        self.assertEqual(row["choices"][0]["message"], {"role": "assistant", "content": "HELLO"})
        self.assertEqual((row["choices"][0]["finish_reason"], row["choices"][0]["index"]), ("stop", 0))
        self.assertEqual(row["usage"], {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}})
        self.assertEqual(row["x_k80"], {"mode": "simulated", "telemetry": "synthetic", "seed": 4, "read": 5})
        events = s.stream(stream_options={"include_usage": True})
        self.assertEqual(events[0]["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events[:-2] if e["choices"]), "HELLO")
        self.assertEqual({c["index"] for e in events[:-1] for c in e["choices"]}, {0}, "all of it is one answer")
        self.assertEqual((events[-3]["choices"][0]["finish_reason"], events[-3]["x_k80"]["telemetry"]), ("stop", "synthetic"))
        self.assertEqual((events[-2]["choices"], events[-2]["usage"]["completion_tokens"], events[-1]), ([], 5, "[DONE]"))
        self.assertEqual(s.end(), 0)
        self.assertEqual(self.latch()["state"], "armed")

    def test_answer_without_a_text(self):
        """The first token is the end. Even that is a stream with a beginning."""
        self.spell("")
        s = self.serve()
        self.assertEqual(s.chat()[1]["choices"][0]["message"], {"role": "assistant", "content": ""})
        self.assertEqual([e if e == "[DONE]" else e["choices"][0]["finish_reason"] for e in s.stream()], [None, "stop", "[DONE]"])

    def test_one_request_for_a_connection(self):
        """The server says so and closes it. Otherwise whoever reads a stream to its end would wait for a while. A client that sends more
        meanwhile, as if there could be another request, isn't one that has left."""
        self.spell("HELLO")
        self.worker["trouble"] = {"1": "late 0.3", "7": "late 0.3"}
        s = self.serve()
        for n, stream in enumerate((False, True)):
            with self.subTest(stream=stream), socket.create_connection(("127.0.0.1", s.port), timeout=5) as c:
                c.sendall(post(s.port, json.dumps({"messages": USER, "temperature": 0, "reasoning_effort": "none", "stream": stream}).encode()))
                until(lambda: len(self.log("operation")) >= 6 * n + 2)
                c.sendall(b"\r\n")
                head, data = everything(c).split(b"\r\n\r\n", 1)
                status, *lines = head.decode().split("\r\n")
                heads = dict(line.split(": ", 1) for line in lines)
                self.assertEqual((status, heads["Connection"]), ("HTTP/1.1 200 OK", "close"))
                if stream:
                    self.assertEqual((heads["Content-Type"], heads["Cache-Control"], heads.get("Content-Length")), ("text/event-stream; charset=utf-8", "no-cache", None))
                    self.assertEqual(heads["Transfer-Encoding"], "chunked")
                    self.assertTrue(data.endswith(b"\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n"), data[-200:])
                else:
                    self.assertEqual((heads["Content-Type"], int(heads["Content-Length"])), ("application/json; charset=utf-8", len(data)))
                    self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "HELLO")

    def test_server_that_dies_in_a_stream(self):
        """Its client has to see that the answer broke off. The end of the connection alone would look like the end of the text."""
        self.spell("HELLO")
        self.worker["trouble"] = {"3": "late 1"}
        s = self.serve()
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
        self.addCleanup(c.close)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": USER, "temperature": 0, "stream": True}), {"Content-Type": "application/json"})
        r = c.getresponse()
        until(lambda: len(self.log("operation")) == 4)
        s.process.kill()
        self.assertEqual(r.status, 200)
        self.assertRaises(http.client.IncompleteRead, r.read)
        until(lambda: self.latch()["state"] == "armed")  # the guard has closed the worker, as always when its server has left

    def test_client_of_http_1_0(self):
        """It knows no chunks. A proxy may ask like that."""
        self.spell("HELLO")
        s = self.serve()
        with socket.create_connection(("127.0.0.1", s.port), timeout=5) as c:
            c.sendall(post(s.port, json.dumps({"messages": USER, "temperature": 0, "stream": True}).encode()).replace(b"HTTP/1.1", b"HTTP/1.0", 1))
            head, data = everything(c).split(b"\r\n\r\n", 1)
        self.assertNotIn(b"Transfer-Encoding", head)
        *events, done, end = data.split(b"\n\n")
        self.assertEqual((done, end), (b"data: [DONE]", b""))
        self.assertEqual("".join(json.loads(e.removeprefix(b"data: "))["choices"][0]["delta"].get("content", "") for e in events), "HELLO")

    def test_thinking_stop_and_length(self):
        self.worker["tokens"] = [34, A, A + 1, 35, A + 2, A + 3, A + 4, 2]
        s = self.serve()
        message = s.chat(reasoning_effort="high", max_tokens=20)[1]["choices"][0]["message"]
        self.assertEqual(message, {"role": "assistant", "content": "CDE", "reasoning_content": "AB"})
        self.assertEqual(s.end(), 0)
        (self.at / "server.err").unlink()
        self.worker["tokens"] = [A, A + 1, A + 2]
        s = self.serve()
        choice = s.chat(stop="CA")[1]["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("AB", "stop"))
        choice = s.chat(max_tokens=2)[1]["choices"][0]
        self.assertEqual((len(choice["message"]["content"]), choice["finish_reason"]), (2, "length"))
        choice = s.chat(max_tokens=3, stop="CX")[1]["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("ABC", "length"), "the C was held back, and no X came")

    def test_markers_are_never_answered(self):
        self.worker["tokens"] = [3, 0, 17]  # [INST], <unk>, [SYSTEM_PROMPT]: the best candidate each time
        s = self.serve()
        text = s.chat(max_tokens=3)[1]["choices"][0]["message"]["content"]
        self.assertNotIn("[", text)
        self.assertEqual([r["command"] for r in self.log("operation")], ["PROMPT", "STEP", "STEP"])

    def test_only_markers(self):
        """The model offers nothing that may be said here. That is no fault of the card, so the worker goes on."""
        self.worker["top"] = [0, 1, *range(3, 21)]
        s = self.serve()
        status, row = s.chat()
        self.assertEqual((status, row["error"]["type"]), (500, "server_error"), row)
        self.assertEqual(json.loads(s.ask(path="/health")[1])["state"], "ready")
        self.assertEqual(s.end(), 0, s.words())

    def test_next_turn_continues(self):
        self.spell("OK")
        s = self.serve()
        s.chat()
        status, row = s.chat(messages=USER + [{"role": "assistant", "content": "OK"}, {"role": "user", "content": "go on"}])
        self.assertEqual(status, 200, row)
        self.assertEqual(row["usage"]["prompt_tokens_details"]["cached_tokens"], 7)
        self.assertEqual(self.log("operation")[3]["command"], "MORE")

    def test_edited_question(self):
        """The client changes its last question, or asks the same one again. With `prefix_reuse` only that question is read, and the answer says so.
        Without it each of them is read from the beginning, in the same operations as ever."""
        said = USER + [{"role": "assistant", "content": "OK"}]
        for reuse, commands in ((True, (["FIRST", "MARK", "MORE"], ["EDIT"], ["EDIT"], ["EDITPUSH", "MORE"])),
                                (False, (["PROMPT"], ["FIRST", "STEP"], ["FIRST", "STEP"], ["FIRST", "MORE"]))):
            self.setUp()
            self.row["prefix_reuse"] = reuse
            self.spell("OK")
            s = self.serve()
            for (question, stream), expected in zip((("go on", False), ("go away", False), ("go away", True), ("go round in circles", True)), commands):
                with self.subTest(question, stream=stream, reuse=reuse):
                    asked, before = {"messages": said + [{"role": "user", "content": question}]}, len(self.log("operation"))
                    if stream:
                        *events, usage, done = s.stream(**asked, stream_options={"include_usage": True})
                        text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
                        usage, facts = usage["usage"], events[-1]["x_k80"]
                    else:
                        status, row = s.chat(**asked)
                        self.assertEqual(status, 200, row)
                        text, usage, facts = row["choices"][0]["message"]["content"], row["usage"], row["x_k80"]
                    self.assertEqual(text, "OK")
                    known, all_of_it = 9 if reuse and expected[0].startswith("EDIT") else 0, 9 + len(question) + 1
                    self.assertEqual(usage, {"prompt_tokens": all_of_it, "completion_tokens": 2, "total_tokens": all_of_it + 2, "prompt_tokens_details": {"cached_tokens": known}})
                    self.assertEqual(facts["read"], all_of_it - known)
                    rows = self.log("operation")[before:]
                    self.assertEqual([r["command"] for r in rows], expected + ["STEP", "STEP"])
                    self.assertEqual(rows[-3]["fed"][9:-1], [A + ord(c) - ord("A") for c in question], "all of the question, and nothing of the last one")
            self.assertEqual(s.end(), 0, s.words())
            self.assertEqual(self.latch()["state"], "armed")

    def test_client_that_leaves_in_an_edit(self):
        """It has changed its question and is gone before all of that is read. If it comes back, the rest is read, and somebody with another question
        behind the same conversation needs no more than that question."""
        said = USER + [{"role": "assistant", "content": "OK"}]
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.setUp()
                self.row["prefix_reuse"] = True
                self.limits["chunk"] = 4
                self.spell("OK")
                self.worker["trouble"] = {"EDITPUSH": "late 0.5"}
                s = self.serve()

                def ask(question):
                    status, row = s.chat(messages=said + [{"role": "user", "content": question}])
                    self.assertEqual((status, row["choices"][0]["message"]["content"]), (200, "OK"))
                    return row["usage"]["prompt_tokens_details"]["cached_tokens"], [r["command"] for r in self.log("operation")][-4:-2]

                self.assertEqual(ask("go on"), (0, ["PUSH", "MORE"]))
                with socket.create_connection(("127.0.0.1", s.port)) as c:
                    c.sendall(post(s.port, json.dumps({"messages": said + [{"role": "user", "content": "go round in circles"}], "temperature": 0,
                                                       "reasoning_effort": "none", "stream": stream}).encode()))
                    until(lambda: self.log("operation")[-1]["command"] == "EDITPUSH")
                until(lambda: json.loads(s.ask(path="/health")[1])["state"] == "ready")
                self.assertEqual(self.log("operation")[-1]["command"], "EDITPUSH", "nobody needs the rest")
                self.assertEqual(ask("go round in circles"), (13, ["PUSH", "MORE"]))
                self.assertEqual(ask("go away"), (9, ["EDITPUSH", "MORE"]))
                self.assertEqual(s.end(), 0, s.words())

    def test_who_may_ask(self):
        s = self.serve()
        good = {"messages": USER}
        self.assertEqual(s.ask(good, Host="evil.example")[0], 403)
        self.assertEqual(s.ask(path="/health", Host=f"evil.example:{s.port}")[0], 403)
        self.assertEqual(s.ask(good, Content_Type="text/plain")[0], 400)
        self.assertEqual(s.ask(good, Content_Length="99999999")[0], 400)
        self.assertIn(b"the body is not JSON", s.ask(b"{not json")[1])
        self.assertEqual(s.ask(b"[" * 200000)[0], 400)
        self.assertEqual(s.ask({"messages": USER, "tools": [{}]})[0], 400)
        self.assertEqual(s.ask(good, path="/v1/completions")[0], 404)
        self.assertEqual(s.ask(path="/")[0], 404)
        self.assertIn('Z] "GET / HTTP/1.1" 404 -\n', s.words())
        self.assertEqual(s.ask(path="/health", method="DELETE")[0], 501)
        self.assertEqual(self.log("operation"), [], "none of these reached the worker")
        self.assertEqual(s.ask(good, Host=f"localhost:{s.port}")[0], 200)
        self.assertEqual(json.loads(s.ask(path="/v1/models")[1])["data"][0]["id"], "tiny")
        self.assertEqual(json.loads(s.ask(path="/health")[1])["state"], "ready")
        listening = [line.split()[1] for line in Path("/proc/net/tcp").read_text().splitlines()[1:] if line.split()[3] == "0A"]
        self.assertEqual(listening, [f"0100007F:{s.port:04X}"], "the loopback address and nothing else")

    def test_headers_that_are_wrong(self):
        """Each of them gets an answer. One without the first two or with an odd number must not end in an error of our own."""
        s = self.serve()
        body = json.dumps({"messages": USER}).encode()
        for status, heads in ((403, {"Host": None}), (400, {"Content_Type": None}), (400, {"Content_Length": None}),
                              *((400, {"Content_Length": n}) for n in ("", "0", "-1", "+5", "1_0", "5 5", "\u00b2", "x", (4 << 20) + 1, "9" * 5000))):
            with self.subTest(heads), socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
                c.sendall(post(s.port, body, **heads))
                self.assertTrue(everything(c).startswith(b"HTTP/1.1 %d " % status))
        self.assertNotIn("Traceback", s.words())
        self.assertEqual(self.log("operation"), [])

    def test_half_a_character(self):
        """That is JSON, and what a program writes that cuts a text in the middle of an emoji. No tokenizer takes it, and an answer can name it only
        as JSON does."""
        s = self.serve()
        for body, words in (({"messages": [{"role": "user", "content": "climb \ud83e"}]}, "a text has half a character in it, a surrogate without its partner"),
                            ({"messages": USER, "\ud83e": 1}, "\ud83e is not supported here")):
            status, data = s.ask(body)
            self.assertEqual((status, json.loads(data)["error"]["message"]), (400, words))
        self.assertNotIn("Traceback", s.words())

    def test_log_of_odd_clients(self):
        """Somebody reads it on a terminal, so what a client has sent mustn't steer that. A connection that is reset is no error of ours."""
        s = self.serve()

        def threads():
            return len(os.listdir(f"/proc/{s.process.pid}/task"))

        rest = threads()
        with socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
            c.sendall(b"GET /\x1b[2J\x9b HTTP/1.1\r\nHost: evil.example\r\n\r\n")
            self.assertTrue(everything(c).startswith(b"HTTP/1.1 403 "))
        self.assertIn(r'"GET /\x1b[2J\x9b HTTP/1.1" 403', s.words())
        until(lambda: threads() == rest)
        for data in (b"", b"POST /v1/ch", post(s.port, b"{", Content_Length=500)):
            with self.subTest(data):
                c = socket.create_connection(("127.0.0.1", s.port))
                c.sendall(data)
                until(lambda: threads() > rest)
                c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                c.close()
                until(lambda: threads() == rest)
        self.assertNotRegex(s.words(), "\x1b|Traceback")

    def test_second_request_waits_for_nobody(self):
        self.worker["trouble"] = {"1": "late 1"}
        s = self.serve()
        first = threading.Thread(target=s.chat, kwargs={"max_tokens": 2})
        first.start()
        until(lambda: len(self.log("operation")) == 2)
        for stream in (False, True):
            status, row = s.chat(stream=stream)
            self.assertEqual((status, row["error"]["type"]), (429, "rate_limit_error"), "a stream that hasn't begun has a status too")
        self.assertEqual(json.loads(s.ask(path="/health")[1])["state"], "busy", "health answers meanwhile")
        first.join()
        self.assertEqual(s.chat(max_tokens=1)[0], 200)

    def test_client_that_leaves(self):
        """Nobody needs the rest. A stream would show it when it writes. What is sent as a whole wouldn't, until everything is there."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.setUp()
                self.worker["trouble"] = {"2": "late 0.5"}
                s = self.serve()
                with socket.create_connection(("127.0.0.1", s.port)) as c:
                    c.sendall(post(s.port, json.dumps({"messages": USER, "reasoning_effort": "none", "stream": stream, "max_tokens": 40}).encode()))
                    until(lambda: len(self.log("operation")) == 3)
                until(lambda: json.loads(s.ask(path="/health")[1])["state"] == "ready")
                self.assertLess(len(self.log("operation")), 6)
                self.assertEqual(s.chat(max_tokens=1)[0], 200, "the worker is well")

    def test_client_that_closes_one_side(self):
        """As socat does when its own input ends. That counts as one that has left. It can still read, so it hears why, and that the server isn't ending."""
        s = self.serve()
        for stream in (False, True):
            with self.subTest(stream=stream), socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
                c.sendall(post(s.port, json.dumps({"messages": USER, "stream": stream}).encode()))
                c.shutdown(socket.SHUT_WR)
                said = everything(c)
                self.assertTrue(said.startswith(b"HTTP/1.1 503 "), said)
                self.assertIn(b"the client has closed its side of the connection", said)
        self.assertEqual(json.loads(s.ask(path="/health")[1])["state"], "ready")

    def faults(self, trouble=None, order=None, **body):
        """A fault at the third operation. What a client saw, and what came after."""
        self.spell("ABCDEF")
        self.worker["trouble"] = {"2": trouble or "late 1"}
        s = self.serve()
        worker = self.log("start")[0]["pid"]
        if order:
            threading.Thread(target=lambda: (until(lambda: len(self.log("operation")) == 3), self.order(order))).start()
        got = s.stream() if body.get("stream") else s.chat()
        self.assertFalse(alive(worker))
        self.assertEqual(self.latch()["state"], "tripped")
        status, data = s.ask(path="/health")
        self.assertEqual((status, json.loads(data)["state"]), (503, "fault"))
        self.assertEqual(s.chat()[0], 503, "and nothing starts a worker again")
        self.assertEqual(len(self.log("start")), 1)
        self.assertEqual(s.end(), 1)
        again = Served(self, self.lay())
        self.assertEqual(again.process.wait(20), 1, "nor does a new server, before somebody has looked")
        self.assertEqual(len(self.log("start")), 1)
        return got

    def test_fault_whole(self):
        for how in ({"trouble": "exit 1"}, {"order": "breach"}, {"order": "freeze"}):
            with self.subTest(how):
                self.setUp()
                status, row = self.faults(**how)
                self.assertEqual((status, list(row)), (503, ["error"]), "no part of the answer")

    def test_fault_in_a_stream(self):
        for how in ({"trouble": "exit 1"}, {"trouble": "nan"}, {"order": "revoke"}):
            with self.subTest(how):
                self.setUp()
                events = self.faults(stream=True, **how)
                self.assertNotIn("[DONE]", events)
                self.assertIn("error", events[-1])
                self.assertTrue(all(e["choices"][0]["finish_reason"] is None for e in events[:-1]))
                self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]), "AB", "what came before the fault")

    def test_log_in_a_file(self):
        """The guard writes to no file. So the server has to, or what the worker said before a fault is lost."""
        self.faults(trouble="noisy 4000", order="revoke")
        self.assertEqual((self.at / "server.err").read_text().count("fitq: a long story\n"), 4000 // 19)

    def test_log_that_nobody_reads(self):
        """The server's own log stands still, on a pager or a disk that hangs, in the middle of an answer and with a worker that has much to
        say. That holds up the server and not the guard."""
        self.worker["trouble"] = {"1": "noisy 4000000"}
        read, write = os.pipe()
        p = subprocess.Popen([sys.executable, "-B", str(SERVE / "server.py"), str(self.lay())], stderr=write, stdout=subprocess.DEVNULL)
        self.addCleanup(lambda: (p.kill(), p.wait(), os.close(read)))
        os.close(write)
        said = b""
        while b"/127.0.0.1:" not in said or not said.endswith(b"\n"):
            said += os.read(read, 4096)
        with socket.create_connection(("127.0.0.1", int(said.split(b"/127.0.0.1:")[1]))) as c:
            c.sendall(post(c.getpeername()[1], json.dumps({"messages": USER, "max_tokens": 5}).encode()))
            until(lambda: len(self.log("operation")) == 2)
            worker = self.log("start")[0]["pid"]
            time.sleep(0.5)  # until every buffer in between is full
            self.order("revoke")
            self.assertLess(until(lambda: not alive(worker), 3), 0.3)
            until(lambda: self.latch().get("supervisor"))
            self.assertEqual((self.latch()["state"], self.latch()["reason"]), ("tripped", "lease"))

    def test_end_during_an_answer(self):
        for number, stream in ((signal.SIGTERM, False), (signal.SIGINT, False), (signal.SIGHUP, False), (signal.SIGTERM, True)):
            with self.subTest(number, stream=stream):
                self.setUp()
                self.worker["trouble"] = {"1": "late 0.5"}
                s = self.serve()
                got = []
                t = threading.Thread(target=lambda: got.append(s.stream() if stream else s.chat()))
                t.start()
                until(lambda: len(self.log("operation")) == 2)
                self.assertEqual(s.end(number), 0)
                t.join()
                if stream:
                    *events, last = got[0]
                    self.assertEqual(last["error"]["type"], "service_unavailable", "and no [DONE] after half an answer")
                    self.assertTrue(events and all(e["choices"][0]["finish_reason"] is None for e in events))
                else:
                    self.assertEqual(got[0][0], 503)
                self.assertEqual(self.latch()["state"], "armed")
                self.assertEqual(len(self.log("quit")), 1)

    def test_end_during_a_prompt(self):
        """A long one takes many operations, and nobody needs the rest of them."""
        self.limits["chunk"] = 1
        self.worker["trouble"] = {"1": "late 0.5"}
        s = self.serve()
        got = []
        t = threading.Thread(target=lambda: got.append(s.chat()))
        t.start()
        until(lambda: len(self.log("operation")) == 2)
        self.assertEqual(s.end(), 0, s.words())
        t.join()
        self.assertEqual((got[0][0], got[0][1]["error"]["message"]), (503, "the server is ending"))
        self.assertEqual((len(self.log("operation")), self.latch()["state"]), (2, "armed"))

    def test_signal_that_another_thread_gets(self):
        """The kernel gives it to any thread, mostly to the first one, and more often to another while requests come in. Python runs the handler
        in the first one alone, and that has to wake up for it."""
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(number):
                self.setUp()
                s = self.serve()
                other = max(int(t.name) for t in Path(f"/proc/{s.process.pid}/task").iterdir())
                self.assertNotEqual(other, s.process.pid)
                self.assertEqual(ctypes.CDLL(None).tgkill(s.process.pid, other, number), 0)
                self.assertEqual(s.process.wait(10), 0, s.words())
                self.assertEqual(self.latch()["state"], "armed")

    def test_signal_to_every_process(self):
        """systemd does that at each stop unless the unit says KillMode=mixed. Worker and supervisor die of it, which is a fault. Nothing shields
        them, because somebody who ends the supervisor to stop everything at once has to be heard."""
        s = self.serve()
        guard = child_of(s.process.pid, "guard.py")
        pids = [*children(guard), guard, s.process.pid]
        self.assertEqual(len(pids), 4)
        for pid in pids:
            os.kill(pid, signal.SIGTERM)
        self.assertEqual(s.process.wait(10), 1, s.words())
        self.assertEqual((self.latch()["state"], self.log("quit")), ("tripped", []))
        self.assertEqual([pid for pid in pids if alive(pid)], [])

    def test_nothing_to_do(self):
        """The server looks for a signal ten times a second, its idle watch looks at the guard five times and the guard at the lease fifty times.
        One that doesn't rest in between does the same, and takes a whole processor from the programs that work."""
        s = self.serve()
        pids = s.process.pid, child_of(s.process.pid, "guard.py")

        def spent():
            ticks = [int(n) for p in pids for n in Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[11:13]]
            return sum(ticks) / os.sysconf("SC_CLK_TCK")

        before = spent()
        time.sleep(1)
        self.assertLess(spent() - before, 0.3)

    def test_nothing_is_left_of_a_session(self):
        """A server lives for weeks, and starts a guard again each time somebody asks after a pause."""
        self.limits["idle"] = 0.05
        s, seen = self.serve(), []
        closed = lambda: json.loads(s.ask(path="/health")[1])["state"] == "closed"
        until(closed)
        for _ in range(4):
            self.assertEqual(s.chat(max_tokens=1)[0], 200)
            until(closed)
            until(lambda: len(os.listdir(f"/proc/{s.process.pid}/task")) == 3)  # main, idle and http, once the one that has just answered is gone
            seen.append((len(os.listdir(f"/proc/{s.process.pid}/fd")), children(s.process.pid)))
        self.assertEqual(seen, [(seen[0][0], {})] * 4, "descriptors and children")

    def test_fault_while_it_ends(self):
        """Every client got a right answer, and then the worker doesn't end as it should. Whoever started the server hears it."""
        self.worker["quit"] = "1"
        s = self.serve()
        self.assertEqual(s.chat()[0], 200)
        self.assertEqual(s.end(), 1)
        self.assertIn("didn't close cleanly", s.words())
        self.assertEqual(self.latch()["state"], "tripped")

    def test_end_while_loading(self):
        self.worker["load"] = 1
        s = Served(self, self.lay(), wait=False)
        until(lambda: self.log("start"), 10)
        self.assertEqual(s.end(), 0, s.words())
        self.assertEqual((len(self.log("quit")), self.latch()["state"]), (1, "armed"), "closed as always, not killed")

    def test_too_many_clients(self):
        s = self.serve()
        crowd = [socket.create_connection(("127.0.0.1", s.port)) for _ in range(16)]
        try:
            with socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
                self.assertTrue(c.recv(100).startswith(b"HTTP/1.1 503 "))
        finally:
            for c in crowd:
                c.close()
        time.sleep(0.3)
        self.assertEqual(s.chat(max_tokens=1)[0], 200)

    def test_half_a_body(self):
        """Even one that makes sense as it is. The rest could have said something else."""
        s = self.serve()
        for body in (b"{", json.dumps({"messages": USER}).encode()):
            with self.subTest(body), socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
                c.sendall(post(s.port, body, Content_Length=500))
                c.shutdown(socket.SHUT_WR)
                said = everything(c)
                self.assertTrue(said.startswith(b"HTTP/1.1 400 "), said)
                self.assertIn(b"shorter than its Content-Length", said)
        self.assertEqual(self.log("operation"), [])

    def test_a_body_that_never_comes(self):
        """It ends after a while, which is shorter here. Until then the worker is free for others."""
        hasty = self.at / "hasty.py"
        hasty.write_text(f"import sys\nsys.path.insert(0, {str(SERVE)!r})\nimport server\nserver.PATIENCE = 0.5\nsys.exit(server.main(sys.argv[1:]))\n")
        s = Served(self, self.lay(), program=hasty)
        with socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
            c.sendall(post(s.port, b"{", Content_Length=500))
            self.assertEqual(s.chat()[0], 200)
            self.assertTrue(c.recv(1000).startswith(b"HTTP/1.1 408 "))
        self.assertEqual(s.end(), 0, s.words())

    def test_port(self):
        """If somebody else has it, that shows before a worker loads, because on a card that takes long. It opens only once a worker is there."""
        with socket.create_server(("127.0.0.1", 0)) as other:
            self.row["port"] = port = other.getsockname()[1]
            s = self.serve()
            self.assertEqual((s.process.wait(10), self.log(), self.latch()["state"]), (2, [], "armed"))
            self.assertRegex(s.words(), r"\Aserve: .* in use\n\Z")
        self.worker["load"] = 1
        s = Served(self, self.lay(), wait=False)
        until(lambda: self.log("start"), 10)
        self.assertRaises(ConnectionRefusedError, socket.create_connection, ("127.0.0.1", port), 5)
        until(lambda: f"http://127.0.0.1:{port}\n" in s.words(), 10)
        socket.create_connection(("127.0.0.1", port), timeout=5).close()

    def test_port_that_somebody_opens_meanwhile(self):
        """Two can take the same port as long as neither has opened it. The one that comes second closes its worker as it should."""
        self.worker["load"] = 1
        with socket.socket() as other:
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            other.bind(("127.0.0.1", 0))
            self.row["port"] = other.getsockname()[1]
            s = Served(self, self.lay(), wait=False)
            until(lambda: self.log("start"), 10)
            other.listen()
            self.assertEqual(s.process.wait(10), 1)
        self.assertRegex(s.words(), r"(?m)^serve: .* in use$")
        self.assertNotIn("Traceback", s.words())
        self.assertEqual((len(self.log("quit")), self.latch()["state"]), (1, "armed"))

    def test_no_supervisor_no_port(self):
        self.supervisor["mute"] = True
        self.limits["hello"] = 0.5
        s = self.serve()
        self.assertEqual(s.process.wait(10), 1)
        self.assertNotRegex(s.words(), "http://|Traceback")
        self.assertEqual(self.log(), [])

    def test_command_line(self):
        path = str(self.lay())
        for words in ([], [path, path], ["--help"], ["--yes", path], [path, "--yes"]):
            with self.subTest(words):
                done = subprocess.run([sys.executable, "-B", str(SERVE / "server.py"), *words], capture_output=True, text=True, timeout=10)
                self.assertEqual((done.returncode, done.stdout), (2, ""))
                self.assertIn("server.py CONFIG [--on-the-spare-k80]", done.stderr)
        self.assertEqual(self.log(), [])

    def test_native_needs_the_flag(self):
        self.row.update(mode="native", devices=["/dev/dri/renderD129", "/dev/dri/renderD130"])
        path = self.at / "serve.json"
        path.write_text(json.dumps(self.row))
        s = Served(self, path)
        self.assertEqual(s.process.wait(10), 2)
        self.assertIn("serve: the operator has to give --on-the-spare-k80", s.words())
        self.assertEqual(self.log(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
