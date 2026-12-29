#!/usr/bin/python3 -B
"""An OpenAI-style chat server in front of the native worker. Standard library and `tokenizers`, 127.0.0.1 only.

  server.py CONFIG [--on-the-spare-k80]

  POST /v1/chat/completions   one answer, or server-sent events with "stream": true
  GET  /v1/models
  GET  /health                200 with a worker or able to start one, 503 after a fault

The worker is started before the port is opened, so nobody can ask a server that has no supervisor. Ctrl-C or SIGTERM ends the
answer in progress after its present token, closes the worker, then the supervisor. Exit 0 if all of that was clean.
"""
import json
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat
import settings as configuration
from session import Busy, Session, Unavailable

MOST_BODY = 4 << 20
MOST_CLIENTS = 16
PATIENCE = 15  # seconds for a client that doesn't send or doesn't read


def answer(session, tokenizer, request, say, cancelled):
    """Reads the prompt and writes the answer through say(kind, text). Returns the reason it ended and the counts."""
    sampler = chat.Sampler(request.seed, request.temperature, request.top_p)
    thought, text = chat.Text(), chat.Text(request.stops)
    out, thinking, finish = 0, False, None
    # Without the option nobody looks for the place, and the session wouldn't use it.
    mark = chat.last_instruction(tokenizer, request.prompt) if session.s.prefix_reuse else None
    with session.turn() as worker:
        known, top = worker.read(request.prompt, cancelled, mark=mark)
        read = len(worker.fed)
        while finish is None:
            if top is None:
                finish = "cancelled"
                break
            banned = tokenizer.controls - {tokenizer.end, tokenizer.unthink if thinking else tokenizer.think}
            token = sampler.choose(top, banned)
            if token == tokenizer.end:
                finish = "stop"
                break
            out += 1
            if token in (tokenizer.think, tokenizer.unthink):
                thinking = token == tokenizer.think
            elif thinking:
                say("reasoning_content", thought.push(tokenizer.piece(token)))
            else:
                say("content", text.push(tokenizer.piece(token)))
            if text.stopped:
                finish = "stop"
            elif out == request.most:
                finish = "length"
            elif cancelled():
                finish = "cancelled"
            else:
                top = worker.step(token)
    say("reasoning_content", thought.flush())
    say("content", text.flush())
    counts = {"prompt_tokens": len(request.prompt), "completion_tokens": out, "total_tokens": len(request.prompt) + out,
              "prompt_tokens_details": {"cached_tokens": known}}
    # Without this an answer from the simulator would look like one from the card.
    facts = {"mode": session.s.mode, "telemetry": session.facts.get("source"), "seed": request.seed, "read": read - known}
    return finish, counts, facts


class Server(ThreadingHTTPServer):
    daemon_threads = False  # so that the end waits for a client to hear why
    allow_reuse_address = True

    def __init__(self, session, tokenizer, port):
        """Takes the port, and server_activate() opens it. In between a worker loads, and a port that somebody else has should show before that."""
        self.session, self.tokenizer = session, tokenizer
        self.room = threading.BoundedSemaphore(MOST_CLIENTS)
        super().__init__(("127.0.0.1", port), Handler, bind_and_activate=False)
        self.server_bind()

    def process_request(self, request, address):
        if not self.room.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            request.settimeout(PATIENCE)
            super().process_request(request, address)
        except BaseException:
            self.room.release()
            raise

    def handle_error(self, request, address):
        """A client that resets its connection while it sends is no error of ours."""
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, address)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.room.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "k80-serve", ""

    def log_date_time_string(self):
        return time.strftime("%FT%TZ", time.gmtime())

    def _json(self, status, row):
        # Half a character can't be sent. Its escape can, and in JSON that is the same.
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode(errors="backslashreplace")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass
        self.close_connection = True

    def _error(self, status, message, kind="invalid_request_error"):
        self._json(status, {"error": {"message": message, "type": kind, "param": None, "code": None}})

    def _local(self):
        """A page in a browser on this machine can reach the port too. It can't fake this header or the content type."""
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._error(403, "this server answers only to 127.0.0.1 and localhost")
        return False

    def do_GET(self):
        if not self._local():
            return
        session = self.server.session
        if self.path == "/health":
            row = session.health()
            self._json(503 if row["state"] == "fault" else 200, row)
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": session.s.name, "object": "model", "created": 0, "owned_by": f"k80-{session.s.mode}",
                                                         "context_length": session.s.context}]})
        else:
            self._error(404, f"there is no {self.path[:100]}")

    def _body(self):
        chat.insist((self.headers.get("Content-Type") or "").split(";")[0].strip().lower() == "application/json", "the content type is not application/json")
        length = self.headers.get("Content-Length") or ""
        chat.insist(re.fullmatch("[0-9]{1,10}", length) and 0 < int(length) <= MOST_BODY, f"Content-Length is missing or above {MOST_BODY}")
        data = self.rfile.read(int(length))
        chat.insist(len(data) == int(length), "the body is shorter than its Content-Length")
        try:
            return json.loads(data)
        except (ValueError, RecursionError) as e:
            raise chat.Refused(f"the body is not JSON: {e}") from None

    def _gone(self):
        """The client has closed its connection. Nothing else can come from it, because one connection carries one request."""
        if self.server.session.closing:
            return True
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def do_POST(self):
        if not self._local():
            return
        if self.path != "/v1/chat/completions":
            return self._error(404, f"there is no {self.path[:100]}")
        session, tokenizer = self.server.session, self.server.tokenizer
        try:
            request = chat.parse(tokenizer, self._body(), session.s.name, session.s.context)
        except chat.Refused as e:
            return self._error(400, str(e))
        except TimeoutError:
            return self._error(408, "the body didn't arrive")
        reply = Stream(self, request) if request.stream else Whole(self, request)
        try:
            reply.finish(*answer(session, tokenizer, request, reply.say, self._gone))
        except Busy as e:
            reply.fail(429, str(e), "rate_limit_error")
        except Unavailable as e:
            reply.fail(503, str(e), "service_unavailable")
        except chat.NoChoice as e:
            reply.fail(500, str(e), "server_error")
        except OSError:
            self.close_connection = True  # the client is gone, the worker is well


class Reply:
    def __init__(self, handler, request):
        self.handler, self.request = handler, request
        self.head = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": handler.server.session.s.name}

    def fail(self, status, message, kind):
        self.handler._error(status, message, kind)

    def cancelled(self):
        """A client that has closed only its own side can still read this."""
        ending = self.handler.server.session.closing
        self.fail(503, "the server is ending" if ending else "the client has closed its side of the connection", "service_unavailable")


class Whole(Reply):
    """Nothing is sent before everything is there. After a fault the client gets the error alone."""

    def __init__(self, *args):
        super().__init__(*args)
        self.texts = {"content": "", "reasoning_content": ""}

    def say(self, kind, text):
        self.texts[kind] += text

    def finish(self, finish, counts, facts):
        if finish == "cancelled":
            return self.cancelled()
        message = {"role": "assistant", "content": self.texts["content"]}
        if self.texts["reasoning_content"]:
            message["reasoning_content"] = self.texts["reasoning_content"]
        self.handler._json(200, {**self.head, "object": "chat.completion", "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
                                 "usage": counts, "x_k80": facts})


class Stream(Reply):
    """Each piece has passed the lease check that followed its operation. After a fault comes an error event, and neither a
    finish_reason nor [DONE]. All of it goes out in chunks with an empty one at the end, so that a client sees it if this server dies. The
    end of the connection alone would look like the end of the answer."""

    def __init__(self, handler, request):
        super().__init__(handler, request)
        self.begun, self.chunks = False, handler.request_version != "HTTP/1.0"  # which has none

    def _event(self, text, last=False):
        data = f"data: {text}\n\n".encode()
        if self.chunks:
            data = b"%x\r\n%b\r\n" % (len(data), data) + (b"0\r\n\r\n" if last else b"")
        self.handler.wfile.write(data)
        self.handler.wfile.flush()

    def _chunk(self, choices, **more):
        self._event(json.dumps({**self.head, "object": "chat.completion.chunk", "choices": choices, **more}, ensure_ascii=False))

    def _begin(self):
        if self.begun:
            return
        self.begun = True
        self.handler.close_connection = True
        self.handler.send_response(200)
        for name, value in (("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-cache"), ("Connection", "close")):
            self.handler.send_header(name, value)
        if self.chunks:
            self.handler.send_header("Transfer-Encoding", "chunked")
        self.handler.end_headers()
        self._chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])

    def say(self, kind, text):
        if text:
            self._begin()
            self._chunk([{"index": 0, "delta": {kind: text}, "finish_reason": None}])

    def finish(self, finish, counts, facts):
        if finish == "cancelled":
            return self.cancelled()
        self._begin()
        self._chunk([{"index": 0, "delta": {}, "finish_reason": finish}], x_k80=facts)
        if self.request.usage_chunk:
            self._chunk([], usage=counts)
        self._event("[DONE]", last=True)

    def fail(self, status, message, kind):
        if not self.begun:
            return super().fail(status, message, kind)
        try:
            self._event(json.dumps({"error": {"message": message, "type": kind, "param": None, "code": None}}), last=True)
        except OSError:
            pass


def main(argv):
    flag = configuration.FLAG in argv
    paths = [a for a in argv if a != configuration.FLAG]
    if len(paths) != 1 or paths[0].startswith("-"):
        sys.stderr.write(__doc__)
        return 2
    try:
        path = Path(paths[0]).resolve()
        s = configuration.load(path, flag)
        tokenizer = chat.Tokenizer(s.tokenizer, s.tokenizer_sha256, s.vocabulary)
        session = Session(path, s)
        server = Server(session, tokenizer, s.port)
    except (configuration.Unusable, OSError, ValueError, ImportError) as e:
        sys.stderr.write(f"serve: {e}\n")
        return 2
    stopping = serving = False

    def stop(*_):
        # A handler can interrupt the main thread while it owns a lock.
        nonlocal stopping
        stopping = True

    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, stop)
    try:
        with session.turn():
            pass
        server.server_activate()
        threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
        serving = True
        sys.stderr.write(f"serve: {s.mode} worker, {session.facts['source']} telemetry, http://127.0.0.1:{server.server_address[1]}\n")
        sys.stderr.flush()
        # Python runs the handler here even when the signal reached another
        # thread. Come back to Python periodically in that case.
        while not stopping:
            time.sleep(0.1)
    except (Unavailable, OSError) as e:
        sys.stderr.write(f"serve: {e}\n")
        return 1
    finally:
        session.close()
        if serving:
            server.shutdown()  # which waits for good if nobody has begun to serve
        server.server_close()
    if session.trouble:
        sys.stderr.write(f"serve: {session.trouble}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
