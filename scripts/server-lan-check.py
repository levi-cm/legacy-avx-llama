#!/usr/bin/env python3
"""llama-server LAN exposure check (tasks 078 + 079, D27): API key on every route, key path, request bounds/limits.

The target box serves on the LAN with an API key (kit/serve.sh). This script starts llama-server the
way kit/serve.sh does (key only in the LLAMA_API_KEY environment variable, never in argv), on
127.0.0.1 with a tiny model and 1 thread, and checks:

  routes        every route server.cpp registers (parsed from the source, so a new route is covered
                automatically) answers 401 without a key, with a wrong key, with the key plus or minus
                one character, and does not answer 401 with the key (Bearer or X-Api-Key). Only
                /health and /v1/health (and the static UI files) are public. Unknown paths need the key
                too (no 404 probing). The WebSocket upgrade of /v1/realtime needs the key.
  multi-key     LLAMA_API_KEY="k1,k2": both keys work (the constant-time compare checks every key)
  leaks         the key is not in the server log (at -lv 4), not in GET /props, /slots, /v1/models;
                GET /slots is off by default (task 079)
  bounds        a prompt longer than the context is rejected before any prefill; with -n -1 (default) a
                request's n_predict is kept and n_predict = 2^31-1 stops at the context (no context shift by
                default); n_cmpl > n_parallel is rejected; n_probs is clamped to --n-probs-max (default 20)
  limits        (task 079) a second server with -n 8 --slots --n-probs-max 5: max_tokens / n_predict above -n
                (or absent, or -1) stop at 8, below it are kept, on /completion, /v1/completions,
                /v1/chat/completions, /infill (if the model has FIM tokens), streamed, and a resumed
                X-Conversation-Id stream (client disconnects, GET /v1/stream replays); n_probs / logprobs /
                top_logprobs at and above the cap give 5 entries; GET /slots answers without prompt or
                generated text even with LLAMA_SERVER_SLOTS_DEBUG=1 (upstream then adds both)
  multi-key     (also) --slots --no-slots: the later --no-slots turns /slots off again
  bind          without a key the server refuses a non-loopback bind (192.0.2.1, TEST-NET, never
                local) and a host *name* that merely starts with "127." - before it opens a socket

Nothing listens beyond loopback: the refusal cases use addresses this machine cannot bind.

usage:
  python scripts/server-lan-check.py --model <tiny gguf> [--bin .dev/build-snb/bin/llama-server]
                                     [--port N] [--sde PATH | --oracle 'PREFIX'] [--log-dir DIR]
exit code: 0 all checks pass, 1 a check failed, 2 setup/usage error.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time

# obviously fake test keys (64 characters like the kit's `openssl rand -hex 32`); never a real secret
FAKE_KEY = "0078" + "test" * 15
FAKE_KEY_2 = "0078" + "fake" * 15

PUBLIC = {"/health", "/v1/health"}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Fail(Exception):
    pass


def scrubbed_env(extra=None):
    """Environment without any LLAMA_ARG_* / LLAMA_API_KEY the caller's shell may carry."""
    env = {k: v for k, v in os.environ.items() if not (k.startswith("LLAMA_ARG_") or k == "LLAMA_API_KEY")}
    env["LLAMA_LOG_COLORS"] = "0"
    env.update(extra or {})
    return env


class Server:
    def __init__(self, args, tag, env_key, extra=(), extra_env=None):
        self.args = args
        self.tag = tag
        self.env_key = env_key
        self.extra = list(extra)
        self.extra_env = dict(extra_env or {})
        self.port = args.port
        self.log_path = os.path.join(args.log_dir, tag + ".log")
        self.proc = None
        self._log = None

    def argv(self):
        return self.args.prefix + [
            self.args.bin, "-m", self.args.model,
            "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(self.args.ctx), "-np", "2", "-t", "1", "-tb", "1",
            "--no-warmup", "-lv", "4",
        ] + self.extra

    def start(self):
        if any(self.env_key and self.env_key in a for a in self.argv()):
            raise Fail("test bug: the key would be in argv")
        if port_answers(self.port):
            # a stale server (e.g. a child SDE left behind) would answer for this one
            raise Fail("%s: port %d is already in use" % (self.tag, self.port))
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        env = scrubbed_env({"LLAMA_API_KEY": self.env_key} if self.env_key else None)
        env.pop("LLAMA_SERVER_SLOTS_DEBUG", None)
        env.update(self.extra_env)
        self.proc = subprocess.Popen(self.argv(), stdout=self._log, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while time.time() - t0 < self.args.ready_timeout:
            if self.proc.poll() is not None:
                raise Fail("%s: server exited with %s during startup\n%s" % (self.tag, self.proc.returncode, self.tail()))
            try:
                if request(self.port, "GET", "/health", timeout=2.0)[0] == 200:
                    return self
            except OSError:
                pass
            time.sleep(0.2)
        raise Fail("%s: not ready after %ss\n%s" % (self.tag, self.args.ready_timeout, self.tail()))

    def stop(self):
        if self.proc is not None:
            kill_tree(self.proc)
            t0 = time.time()
            while port_answers(self.port) and time.time() - t0 < 30:
                time.sleep(0.2)
        if self._log is not None:
            self._log.close()
            self._log = None

    def log_text(self):
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def tail(self, n=30):
        return "".join(self.log_text().splitlines(keepends=True)[-n:])


def kill_tree(proc):
    """Stops the process and its children: under SDE, terminating sde.exe leaves llama-server running."""
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)


def port_answers(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def request(port, method, path, headers=None, body=None, timeout=60.0, read_body=True):
    """-> (status, body text). Reads only the headers when read_body is False (SSE routes)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        data = None
        hdrs = dict(headers or {})
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=hdrs)
        r = conn.getresponse()
        text = r.read().decode("utf-8", "replace") if read_body else ""
        return r.status, text
    finally:
        conn.close()


def sse_events(port, path, headers=None, body=None, method="POST", timeout=600.0):
    """-> (status, [json payloads of the 'data:' lines]) of an SSE response, read to the end."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=hdrs)
        r = conn.getresponse()
        text = r.read().decode("utf-8", "replace")
        events = []
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    try:
                        events.append(json.loads(payload))
                    except ValueError:
                        pass
        return r.status, events
    finally:
        conn.close()


def sse_start_and_drop(port, path, headers, body, timeout=600.0):
    """Starts a streamed request, reads the status line and the first bytes, then drops the connection."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        hdrs = dict(headers)
        hdrs["Content-Type"] = "application/json"
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=hdrs)
        r = conn.getresponse()
        r.read(1)
        return r.status
    finally:
        conn.close()


def predicted_n(events):
    """Generated tokens of a stream: timings.predicted_n of the last event that has it, else usage."""
    for ev in reversed(events):
        if isinstance(ev, dict) and isinstance(ev.get("timings"), dict) and "predicted_n" in ev["timings"]:
            return int(ev["timings"]["predicted_n"])
        if isinstance(ev, dict) and isinstance(ev.get("usage"), dict) and "completion_tokens" in ev["usage"]:
            return int(ev["usage"]["completion_tokens"])
    return None


def ws_upgrade_status(port, path, headers):
    """Sends a WebSocket upgrade request, returns the HTTP status of the answer."""
    lines = [
        "GET %s HTTP/1.1" % path,
        "Host: 127.0.0.1:%d" % port,
        "Upgrade: websocket",
        "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
        "Sec-WebSocket-Version: 13",
    ] + ["%s: %s" % kv for kv in headers.items()]
    with socket.create_connection(("127.0.0.1", port), timeout=30) as s:
        s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        first = s.recv(256).decode("ascii", "replace").split("\r\n", 1)[0]
    m = re.match(r"HTTP/1\.[01] (\d{3})", first)
    if not m:
        raise Fail("WebSocket %s: unexpected answer %r" % (path, first))
    return int(m.group(1))


def parse_routes(server_cpp):
    """(method, path) of every ctx_http.<verb>("...") in server.cpp; router-only routes use another name."""
    with open(server_cpp, "r", encoding="utf-8") as f:
        src = f.read()
    routes = []
    for verb, path in re.findall(r'ctx_http\.(get|post|del|ws)\s*\(\s*"([^"]+)"', src):
        method = {"get": "GET", "post": "POST", "del": "DELETE", "ws": "WS"}[verb]
        path = re.sub(r":[a-z_]+", "0", path)   # /slots/:id_slot -> /slots/0
        if (method, path) not in routes:
            routes.append((method, path))
    return routes


class Checker:
    def __init__(self):
        self.failures = []
        self.rows = []

    def check(self, ok, what):
        print("%s  %s" % ("ok  " if ok else "FAIL", what), flush=True)
        if not ok:
            self.failures.append(what)


def bad_keys():
    return {
        "none": {},
        "wrong key": {"Authorization": "Bearer " + FAKE_KEY[:-1] + "X"},
        "key + 1 char": {"Authorization": "Bearer " + FAKE_KEY + "0"},
        "key - 1 char": {"Authorization": "Bearer " + FAKE_KEY[:-1]},
        "empty bearer": {"Authorization": "Bearer "},
        "wrong X-Api-Key": {"X-Api-Key": FAKE_KEY_2},
    }


def call(port, method, path, headers):
    if method == "WS":
        return ws_upgrade_status(port, path, headers)
    sse = path in ("/models/sse",)
    body = {} if method == "POST" else None
    try:
        return request(port, method, path, headers=headers, body=body, timeout=30.0 if sse else 120.0,
                       read_body=not sse)[0]
    except socket.timeout:
        if sse and headers:
            return -1   # an open event stream that has not sent its headers yet: accepted, not 401
        raise


def check_routes(c, port, routes):
    good = {"Authorization": "Bearer " + FAKE_KEY}
    for method, path in routes:
        public = path in PUBLIC
        statuses = {}
        for label, hdrs in bad_keys().items():
            statuses[label] = call(port, method, path, hdrs)
        st_good = call(port, method, path, good)
        if public:
            ok = all(s != 401 for s in statuses.values()) and st_good != 401
            c.check(ok, "%s %s is public: %s / key %d" % (method, path, sorted(set(statuses.values())), st_good))
        else:
            ok = all(s == 401 for s in statuses.values()) and st_good != 401
            c.check(ok, "%s %s needs the key: without/wrong %s, with key %d" % (
                method, path, sorted(set(statuses.values())), st_good))
        c.rows.append((method, path, "public" if public else "key", statuses["none"], st_good))


def run_main(args, c, routes):
    srv = Server(args, "main", FAKE_KEY)
    try:
        srv.start()
        port = srv.port
        print("== routes (%d parsed from tools/server/server.cpp) ==" % len(routes))
        check_routes(c, port, routes)

        print("== path variants and headers ==")
        for p in ("/nonexistent", "/health/", "/HEALTH", "/props?x=/health", "/v1/health/../props"):
            st = request(port, "GET", p)[0]
            c.check(st in (400, 401), "GET %s without key -> %d (needs the key or is rejected)" % (p, st))
        st = request(port, "GET", "/props", headers={"X-Api-Key": FAKE_KEY})[0]
        c.check(st == 200, "X-Api-Key with the key -> %d" % st)
        st = request(port, "GET", "/props", headers={"Authorization": FAKE_KEY})[0]
        c.check(st == 200, "Authorization without 'Bearer ' -> %d (accepted, upstream behaviour)" % st)
        st = request(port, "GET", "/props", headers={"Authorization": "Basic " + FAKE_KEY})[0]
        c.check(st == 401, "Authorization 'Basic <key>' -> %d" % st)
        st, body = request(port, "OPTIONS", "/v1/chat/completions",
                           headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        c.check(st in (200, 204) and body == "", "OPTIONS preflight without key -> %d, empty body (no work)" % st)
        st, body = request(port, "POST", "/completion", headers={"Origin": "http://evil.example"},
                           body={"prompt": "hi", "n_predict": 4})
        c.check(st == 401, "cross-origin POST /completion without key -> %d" % st)

        auth = {"Authorization": "Bearer " + FAKE_KEY}
        print("== leaks ==")
        for p in ("/props", "/slots", "/v1/models", "/models"):
            st, body = request(port, "GET", p, headers=auth)
            c.check(FAKE_KEY not in body and FAKE_KEY[-16:] not in body, "GET %s (%d) does not contain the key" % (p, st))
        st, body = request(port, "GET", "/metrics", headers=auth)
        c.check(st == 501, "GET /metrics is off by default -> %d" % st)
        st, body = request(port, "POST", "/props", headers=auth, body={"n_ctx": 1})
        c.check(st >= 400, "POST /props is off by default -> %d" % st)
        st, body = request(port, "POST", "/slots/0?action=save", headers=auth, body={"filename": "x.bin"})
        c.check(st >= 400, "slot save without --slot-save-path -> %d" % st)
        st, body = request(port, "GET", "/slots", headers=auth)
        c.check(st in (404, 501), "GET /slots is off by default (task 079) -> %d" % st)

        print("== bounds ==")
        props = json.loads(request(port, "GET", "/props", headers=auth)[1])
        n_ctx = int(props["default_generation_settings"]["n_ctx"])
        long_prompt = "hello world " * (n_ctx + 64)
        t0 = time.time()
        st, body = request(port, "POST", "/completion", headers=auth,
                           body={"prompt": long_prompt, "n_predict": 1}, timeout=600)
        c.check(st == 400 and "context" in body, "prompt > n_ctx (%d) rejected before prefill -> %d in %.1fs" % (
            n_ctx, st, time.time() - t0))
        st, body = request(port, "POST", "/completion", headers=auth, timeout=1800,
                           body={"prompt": "hello", "n_predict": 2147483647, "temperature": 0.0,
                                 "ignore_eos": True})
        ok = st == 200
        if ok:
            j = json.loads(body)
            used = int(j["timings"]["prompt_n"]) + int(j["timings"]["predicted_n"])
            ok = used <= n_ctx
            c.check(ok, "n_predict = 2^31-1 stops at the context: prompt+generated = %d <= n_ctx %d (stop_type %s)" % (
                used, n_ctx, j.get("stop_type")))
        else:
            c.check(False, "n_predict = 2^31-1 -> HTTP %d: %s" % (st, body[:300]))
        st, body = request(port, "POST", "/completion", headers=auth,
                           body={"prompt": "hello", "n_predict": 1, "n_cmpl": 99})
        c.check(st == 400, "n_cmpl 99 > n_parallel rejected -> %d" % st)
        n = completion_n(port, auth, {"n_predict": 12})
        c.check(n == 12, "-n -1 (default): the request's n_predict 12 is kept -> %s generated" % n)
        for want in (20, 21, 10**9):
            n_top, gs = completion_probs(port, auth, want)
            c.check(n_top == 20 and gs == 20, "n_probs %d with --n-probs-max 20 (default) -> %s entries per token, "
                    "generation_settings.n_probs %s (clamped, task 079)" % (want, n_top, gs))

        print("== server log ==")
    finally:
        srv.stop()
    log = srv.log_text()
    c.check(len(log) > 0 and FAKE_KEY not in log, "server log (%d bytes, -lv 4) does not contain the key" % len(log))
    c.check(FAKE_KEY[:-4] not in log, "server log does not contain the key minus its last 4 characters")


def completion_json(port, auth, extra, path="/completion", prompt="hello"):
    body = {"prompt": prompt, "temperature": 0.0, "ignore_eos": True}
    body.update(extra)
    st, text = request(port, "POST", path, headers=auth, body=body, timeout=900)
    if st != 200:
        return st, None
    return st, json.loads(text)


def completion_n(port, auth, extra, path="/completion"):
    """Tokens generated by a non-streamed legacy completion, None on error."""
    st, j = completion_json(port, auth, extra, path)
    if j is None:
        print("info  %s %s -> HTTP %d" % (path, extra, st))
        return None
    return int(j["timings"]["predicted_n"])


def completion_probs(port, auth, n_probs):
    """(top entries of the first token, generation_settings.n_probs) of a /completion with n_probs."""
    st, j = completion_json(port, auth, {"n_predict": 1, "n_probs": n_probs})
    if j is None:
        return None, None
    probs = j.get("completion_probabilities") or [{}]
    return len(probs[0].get("top_logprobs", [])), j.get("generation_settings", {}).get("n_probs")


def run_limits(args, c):
    """task 079: -n is a hard cap, n_probs capped by --n-probs-max, /slots without prompt/generated text."""
    cap, probs_max, marker = 8, 5, "zq079marker"
    srv = Server(args, "limits", FAKE_KEY, extra=["-n", str(cap), "--slots", "--n-probs-max", str(probs_max)],
                 extra_env={"LLAMA_SERVER_SLOTS_DEBUG": "1"})
    auth = {"Authorization": "Bearer " + FAKE_KEY}
    try:
        srv.start()
        port = srv.port
        print("== limits: -n %d ==" % cap)
        for extra, want in (({"n_predict": 100}, cap), ({"n_predict": 3}, 3), ({}, cap), ({"n_predict": -1}, cap),
                            ({"max_tokens": 100}, cap), ({"n_predict": 2147483647}, cap)):
            st, j = completion_json(port, auth, extra)
            n = int(j["timings"]["predicted_n"]) if j else None
            stop = j.get("stop_type") if j else None
            gs = j.get("generation_settings", {}).get("n_predict") if j else None
            c.check(n == want and gs == want, "POST /completion %s -> %s generated (want %d), stop_type %s, "
                    "generation_settings.n_predict %s" % (extra or "{no n_predict}", n, want, stop, gs))

        st, text = request(port, "POST", "/v1/completions", headers=auth, timeout=900,
                           body={"prompt": "hello", "max_tokens": 100, "temperature": 0.0, "ignore_eos": True})
        n = json.loads(text).get("usage", {}).get("completion_tokens") if st == 200 else None
        c.check(n == cap, "POST /v1/completions max_tokens 100 -> HTTP %d, %s completion tokens" % (st, n))

        for key in ("max_tokens", "max_completion_tokens"):
            st, text = request(port, "POST", "/v1/chat/completions", headers=auth, timeout=900,
                               body={"messages": [{"role": "user", "content": "hello"}], key: 100,
                                     "temperature": 0.0, "ignore_eos": True})
            n = json.loads(text).get("usage", {}).get("completion_tokens") if st == 200 else None
            c.check(n == cap, "POST /v1/chat/completions %s 100 -> HTTP %d, %s completion tokens" % (key, st, n))
        st, text = request(port, "POST", "/v1/chat/completions", headers=auth, timeout=900,
                           body={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2,
                                 "temperature": 0.0, "ignore_eos": True})
        n = json.loads(text).get("usage", {}).get("completion_tokens") if st == 200 else None
        c.check(n == 2, "POST /v1/chat/completions max_tokens 2 (below -n) -> HTTP %d, %s completion tokens" % (st, n))

        st, ev = sse_events(port, "/completion", headers=auth,
                            body={"prompt": "hello", "n_predict": 100, "stream": True, "temperature": 0.0,
                                  "ignore_eos": True})
        n = predicted_n(ev)
        c.check(st == 200 and n == cap, "streamed POST /completion n_predict 100 -> HTTP %d, %s generated" % (st, n))
        st, ev = sse_events(port, "/v1/chat/completions", headers=auth,
                            body={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 100,
                                  "stream": True, "stream_options": {"include_usage": True},
                                  "temperature": 0.0, "ignore_eos": True})
        n = predicted_n(ev)
        c.check(st == 200 and n == cap, "streamed POST /v1/chat/completions max_tokens 100 -> HTTP %d, %s generated" % (st, n))

        conv = "079-limits-conv"
        hdrs = dict(auth)
        hdrs["X-Conversation-Id"] = conv
        st0 = sse_start_and_drop(port, "/v1/chat/completions", hdrs,
                                 {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 100,
                                  "stream": True, "temperature": 0.0, "ignore_eos": True})
        st, ev = sse_events(port, "/v1/stream?conv_id=" + conv, headers=auth, method="GET")
        n = predicted_n(ev)
        c.check(st0 == 200 and st == 200 and n == cap,
                "resumed X-Conversation-Id stream (client dropped, GET /v1/stream) max_tokens 100 -> HTTP %d/%d, %s generated"
                % (st0, st, n))

        st, text = request(port, "POST", "/infill", headers=auth, timeout=900,
                           body={"input_prefix": "def f(", "input_suffix": "):\n    pass\n", "n_predict": 100,
                                 "temperature": 0.0, "ignore_eos": True})
        if st == 200:
            n = int(json.loads(text)["timings"]["predicted_n"])
            c.check(n == cap, "POST /infill n_predict 100 -> %d generated" % n)
        else:
            print("info  POST /infill -> HTTP %d (model has no FIM tokens; same launch path as /completion)" % st)

        print("== limits: --n-probs-max %d ==" % probs_max)
        for want in (probs_max, probs_max + 1, 1000):
            n_top, gs = completion_probs(port, auth, want)
            c.check(n_top == probs_max and gs == probs_max,
                    "n_probs %d -> %s entries per token, generation_settings.n_probs %s" % (want, n_top, gs))
        n_top, gs = completion_probs(port, auth, 3)
        c.check(n_top == 3, "n_probs 3 (below the cap) -> %s entries per token" % n_top)
        st, text = request(port, "POST", "/v1/chat/completions", headers=auth, timeout=900,
                           body={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2,
                                 "logprobs": True, "top_logprobs": 20, "temperature": 0.0})
        n_top = None
        if st == 200:
            content = (json.loads(text)["choices"][0].get("logprobs") or {}).get("content") or [{}]
            n_top = len(content[0].get("top_logprobs", []))
        c.check(n_top == probs_max, "chat logprobs + top_logprobs 20 -> HTTP %d, %s entries per token" % (st, n_top))

        print("== limits: --slots ==")
        completion_json(port, auth, {"n_predict": 2}, prompt="hello " + marker)
        request(port, "POST", "/v1/chat/completions", headers=auth, timeout=900,
                body={"messages": [{"role": "user", "content": marker}], "max_tokens": 2, "temperature": 0.0})
        st, text = request(port, "GET", "/slots", headers=auth)
        ok = st == 200
        slots = json.loads(text) if ok else []
        keys = set()
        for sl in slots:
            keys |= set(sl.keys()) | set(sl.get("params", {}).keys())
        c.check(ok and len(slots) >= 1 and all("n_prompt_tokens" in sl for sl in slots if "id_task" in sl),
                "GET /slots with --slots -> %d, %d slots with token counts and state" % (st, len(slots)))
        c.check(ok and marker not in text and not ({"prompt", "generated", "generation_prompt"} & keys),
                "GET /slots has no prompt / generated text (LLAMA_SERVER_SLOTS_DEBUG=1 set): marker %s, text keys %s"
                % ("absent" if marker not in text else "PRESENT", sorted({"prompt", "generated", "generation_prompt"} & keys)))
    finally:
        srv.stop()


def run_multikey(args, c):
    srv = Server(args, "multikey", FAKE_KEY + "," + FAKE_KEY_2, extra=["--slots", "--no-slots"])
    try:
        srv.start()
        for k in (FAKE_KEY, FAKE_KEY_2):
            st = request(srv.port, "GET", "/props", headers={"Authorization": "Bearer " + k})[0]
            c.check(st == 200, "multi-key: key #%d accepted -> %d" % (1 if k == FAKE_KEY else 2, st))
        st = request(srv.port, "GET", "/props", headers={"Authorization": "Bearer " + FAKE_KEY + "," + FAKE_KEY_2})[0]
        c.check(st == 401, "multi-key: the joined list is not a key -> %d" % st)
        st = request(srv.port, "GET", "/slots", headers={"Authorization": "Bearer " + FAKE_KEY})[0]
        c.check(st in (404, 501), "--slots --no-slots: GET /slots off again -> %d" % st)
    finally:
        srv.stop()


def run_bind_refusal(args, c):
    for host in ("192.0.2.1", "127.attacker.invalid"):
        argv = args.prefix + [args.bin, "-m", args.model, "--host", host, "--port", str(args.port),
                      "-t", "1", "--no-warmup"]
        p = subprocess.Popen(argv, env=scrubbed_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            out = p.communicate(timeout=args.ready_timeout)[0].decode("utf-8", "replace")
            rc = p.returncode
        except subprocess.TimeoutExpired:
            kill_tree(p)
            out, rc = "(timeout)", None
        c.check(rc not in (0, None) and "refusing to listen" in out,
                "no key + --host %s: refused before listening (exit %s)" % (host, rc))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=os.path.join(ROOT, ".dev", "build-snb", "bin", "llama-server"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=0, help="loopback port (default: a free one)")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--sde", default="", help="run llama-server under Intel SDE -snb (path to sde.exe)")
    ap.add_argument("--oracle", default="", help="command prefix for llama-server, e.g. 'qemu-x86_64 -cpu SandyBridge'")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--log-dir", default=os.path.join(ROOT, "tmp", "server-lan-check"))
    ap.add_argument("--server-src", default=os.path.join(ROOT, "tools", "server", "server.cpp"))
    args = ap.parse_args()

    if not os.path.isfile(args.bin) and os.path.isfile(args.bin + ".exe"):
        args.bin += ".exe"
    # absolute native paths: SDE cannot launch a relative forward-slash path on Windows
    args.bin, args.model = os.path.abspath(args.bin), os.path.abspath(args.model)
    for p in (args.bin, args.model, args.server_src):
        if not os.path.isfile(p):
            print("server-lan-check: not found: %s" % p, file=sys.stderr)
            return 2
    os.makedirs(args.log_dir, exist_ok=True)
    args.prefix = shlex.split(args.oracle, posix=os.name != "nt") if args.oracle else ([args.sde, "-snb", "--"] if args.sde else [])
    if args.port == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            args.port = s.getsockname()[1]
    routes = parse_routes(args.server_src)
    if len(routes) < 40:
        print("server-lan-check: only %d routes parsed from %s" % (len(routes), args.server_src), file=sys.stderr)
        return 2

    c = Checker()
    try:
        run_main(args, c, routes)
        run_limits(args, c)
        print("== multiple keys ==")
        run_multikey(args, c)
        print("== bind refusal ==")
        run_bind_refusal(args, c)
    except Fail as e:
        c.check(False, str(e))

    print()
    print("| method | path | auth | no key | with key |")
    print("|---|---|---|---|---|")
    for row in c.rows:
        print("| %s | %s | %s | %s | %s |" % row)
    print()
    if c.failures:
        print("server-lan-check: %d failure(s)" % len(c.failures))
        return 1
    print("server-lan-check: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
