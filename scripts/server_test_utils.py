"""Shared loopback HTTP and process-tree cleanup for llama-server integration checks."""
import http.client
import json
import os
import socket
import subprocess
import time


class Fail(Exception):
    pass


def scrubbed_env(extra=None):
    """Environment without any LLAMA_ARG_* / LLAMA_API_KEY the caller's shell may carry."""
    env = {k: v for k, v in os.environ.items() if not (k.startswith("LLAMA_ARG_") or k == "LLAMA_API_KEY")}
    env["LLAMA_LOG_COLORS"] = "0"
    env.update(extra or {})
    return env


class LoopbackServer:
    def __init__(self, argv, port, log_path, env, ready_timeout):
        self.argv = argv
        self.port = port
        self.log_path = log_path
        self.tag = os.path.basename(log_path)
        self.env = env
        self.ready_timeout = ready_timeout
        self.proc = None
        self._log = None

    def start(self):
        key = self.env.get("LLAMA_API_KEY")
        if key and any(key in a for a in self.argv):
            raise Fail("test bug: the key would be in argv")
        if port_answers(self.port):
            # a stale server (e.g. a child SDE left behind) would answer for this one
            raise Fail("%s: port %d is already in use" % (self.tag, self.port))
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(self.argv, stdout=self._log, stderr=subprocess.STDOUT, env=self.env)
        t0 = time.time()
        while time.time() - t0 < self.ready_timeout:
            if self.proc.poll() is not None:
                raise Fail("%s: server exited with %s during startup\n%s" % (self.tag, self.proc.returncode, self.tail()))
            try:
                if request(self.port, "GET", "/health", timeout=2.0)[0] == 200:
                    return self
            except OSError:
                pass
            time.sleep(0.2)
        raise Fail("%s: not ready after %ss\n%s" % (self.tag, self.ready_timeout, self.tail()))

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
