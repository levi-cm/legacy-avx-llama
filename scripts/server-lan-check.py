#!/usr/bin/env python3
"""llama-server LAN exposure check (task 078, D27): API key on every route, key path, request bounds.

The target box serves on the LAN with an API key (kit/serve.sh). This script starts llama-server the
way kit/serve.sh does (key only in the LLAMA_API_KEY environment variable, never in argv), on
127.0.0.1 with a tiny model and 1 thread, and checks:

  routes        every route server.cpp registers (parsed from the source, so a new route is covered
                automatically) answers 401 without a key, with a wrong key, with the key plus or minus
                one character, and does not answer 401 with the key (Bearer or X-Api-Key). Only
                /health and /v1/health (and the static UI files) are public. Unknown paths need the key
                too (no 404 probing). The WebSocket upgrade of /v1/realtime needs the key.
  multi-key     LLAMA_API_KEY="k1,k2": both keys work (the constant-time compare checks every key)
  leaks         the key is not in the server log (at -lv 4), not in GET /props, /slots, /v1/models
  bounds        a prompt longer than the context is rejected before any prefill; n_predict = 2^31-1
                stops at the context (no context shift by default); n_cmpl > n_parallel is rejected;
                n_probs above the vocabulary is clamped to it (reported, not a failure)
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
    def __init__(self, args, tag, env_key, extra=()):
        self.args = args
        self.tag = tag
        self.env_key = env_key
        self.extra = list(extra)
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
        st, body = request(port, "POST", "/completion", headers=auth,
                           body={"prompt": "hello", "n_predict": 1, "n_probs": 10**9, "temperature": 0.0})
        if st == 200:
            probs = json.loads(body).get("completion_probabilities", [{}])
            n_top = len(probs[0].get("top_logprobs", [])) if probs else 0
            print("info  n_probs = 1e9 accepted, %d entries per token (= vocabulary): no server-side cap" % n_top)
            c.rows.append(("info", "n_probs", "1e9", st, n_top))
        else:
            print("info  n_probs = 1e9 -> HTTP %d" % st)

        print("== server log ==")
    finally:
        srv.stop()
    log = srv.log_text()
    c.check(len(log) > 0 and FAKE_KEY not in log, "server log (%d bytes, -lv 4) does not contain the key" % len(log))
    c.check(FAKE_KEY[:-4] not in log, "server log does not contain the key minus its last 4 characters")


def run_multikey(args, c):
    srv = Server(args, "multikey", FAKE_KEY + "," + FAKE_KEY_2)
    try:
        srv.start()
        for k in (FAKE_KEY, FAKE_KEY_2):
            st = request(srv.port, "GET", "/props", headers={"Authorization": "Bearer " + k})[0]
            c.check(st == 200, "multi-key: key #%d accepted -> %d" % (1 if k == FAKE_KEY else 2, st))
        st = request(srv.port, "GET", "/props", headers={"Authorization": "Bearer " + FAKE_KEY + "," + FAKE_KEY_2})[0]
        c.check(st == 401, "multi-key: the joined list is not a key -> %d" % st)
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
