#!/usr/bin/env python
# HTTP side of scripts/multistream-probe.sh (task 036): send the same N greedy /completion requests
# to a loopback llama-server, either one after another (seq) or all at once (par), print the texts and
# write them plus the timings to a JSON file.
#
#   python scripts/multistream-probe.py <port> <seq|par> <n_predict> <out.json> [prompt ...]
#
# The requests pin the sampler to greedy (temperature 0, top_k 1, fixed seed) and disable the prompt
# cache, so "concurrent == sequential" is a statement about the engine, not about cache reuse.
# PROBE_NPROBS=N also asks for N alternatives per token, which is how a 1-ulp difference between a
# single-stream and a multi-stream step becomes visible (see docs/research/multi-stream-serving.md §6).
import json
import os
import sys
import threading
import time
import urllib.request

if len(sys.argv) < 5:
    sys.exit("usage: multistream-probe.py <port> <seq|par> <n_predict> <out.json> [prompt ...]")

port = int(sys.argv[1])
mode = sys.argv[2]
n_predict = int(sys.argv[3])
out = sys.argv[4]
prompts = sys.argv[5:] or [
    "The quick brown fox jumps over the lazy dog",
    "In the beginning there was nothing but",
    "Numbers: one two three four five six",
]
n_probs = int(os.environ.get("PROBE_NPROBS", "0"))

base = f"http://127.0.0.1:{port}"


def wait_health(timeout=900.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def complete(prompt):
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 1,
        "cache_prompt": False,
        "return_tokens": False,
    }
    if n_probs:
        body["n_probs"] = n_probs
    req = urllib.request.Request(
        base + "/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def main():
    if not wait_health():
        sys.exit("multistream-probe: server did not become healthy")

    res = [None] * len(prompts)
    if mode == "seq":
        for i, p in enumerate(prompts):
            res[i] = complete(p)
    elif mode == "par":
        threads = []
        for i, p in enumerate(prompts):
            def run(i=i, p=p):
                res[i] = complete(p)
            t = threading.Thread(target=run)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
    else:
        sys.exit("multistream-probe: mode must be seq or par")

    rec = []
    for i, r in enumerate(res):
        rec.append({
            "prompt": prompts[i],
            "content": r["content"],
            "probs": r.get("completion_probabilities"),
            "n_predicted": r["tokens_predicted"],
            "stop": r.get("stop_type"),
            "timings": {k: r["timings"][k] for k in
                        ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")},
        })
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "requests": rec}, f, indent=1)
    for i, r in enumerate(rec):
        print(f"[{i}] {r['content']!r} ({r['n_predicted']} toks)")


main()
