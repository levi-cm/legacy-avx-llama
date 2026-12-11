#!/usr/bin/env python
# task 036: compare the kernel-path trace of a 1-stream and a 3-stream decode graph.
#
#   python scripts/multistream-trace.py <log_1slot> <log_3slots> [> table.md]
#
# The logs come from GGML_KERNEL_PATH (ggml-cpu/ggml-cpu.c), written by scripts/multistream-probe.sh:
# one line per computed MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT node with op, dst name, src0 type,
# n (columns), path (repack / repack+glu / plain) and the expert/attention detail. The script prints
# the node-by-node table and a summary; exit 0 means the 1-stream and 3-stream graphs have the same op
# sequence and the same kernel path for every node (only the column counts differ).
import sys


def load(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6:
            continue
        rows.append({"op": f[0], "name": f[1], "type": f[2],
                     "n": int(f[3].split("=")[1]), "path": f[4], "detail": f[5]})
    return rows


def _chunks(rows, idx):
    out, start = [], 0
    for i in idx:
        out.append(rows[start:i + 1])
        start = i + 1
    return [c for c in out if c]


def _uniformity(chunks):
    from collections import Counter
    if not chunks:
        return 0.0
    c = Counter(len(x) for x in chunks).most_common(1)[0][1]
    return c / len(chunks)


def graphs(rows):
    """split into graphs, using whichever anchor gives the most uniform chunk length:
    the logits matmul (`result_output`, the last op of a decode graph) or the first op's name"""
    cand = [
        _chunks(rows, [i for i, r in enumerate(rows) if r["name"] == "result_output"]),
        _chunks(rows, [i for i, r in enumerate(rows)
                       if (r["op"], r["name"]) == (rows[0]["op"], rows[0]["name"])]),
    ]
    return max(cand, key=_uniformity)


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ga, gb = graphs(a), graphs(b)
    from collections import Counter
    len_a = Counter(len(g) for g in ga).most_common(1)[0][0]
    len_b = Counter(len(g) for g in gb).most_common(1)[0][0]
    # the token count of a graph is its first matmul's column count (the logits matmul only sees the
    # last prompt token in a prefill graph, so `result_output` cannot be used for this)
    def is_n(g, n):
        fa = [r["n"] for r in g if r["op"] == "FLASH_ATTN_EXT"]
        return g[0]["n"] == n and all(x == n for x in fa)
    # steady state: use the last graph of each run (the first ones can be boundary steps, where only
    # the slots that asked for logits run the last layer + head and the column count is lower)
    g1 = next((g for g in reversed(ga) if len(g) == len_a and is_n(g, 1)), None)
    g3 = next((g for g in reversed(gb) if len(g) == len_b and is_n(g, 3)), None)
    if g1 is None or g3 is None:
        print("no n=1 or no n=3 graph found", file=sys.stderr)
        return 1

    print(f"# graphs: {len(ga)} (1-slot run) / {len(gb)} (3-slot run); "
          f"nodes per graph: {len(g1)} / {len(g3)}")
    print()
    print("| op | node | src0 | n (1 slot) | n (3 slots) | path (1 slot) | path (3 slots) |")
    print("|---|---|---|---:|---:|---|---|")
    bad = 0
    for x, y in zip(g1, g3):
        if x["op"] != y["op"] or x["type"] != y["type"]:
            print(f"| **{x['op']} / {y['op']}** | {x['name']} / {y['name']} (structural) | "
                  f"{x['type']} / {y['type']} | {x['n']} | {y['n']} | {x['path']} | {y['path']} |")
            bad += 1
            continue
        flag = ""
        if x["path"] != y["path"]:
            flag = " **PATH CHANGED**"
            bad += 1
        print(f"| {x['op']} | {x['name']} | {x['type']} | {x['n']} | {y['n']} | "
              f"{x['path']} | {y['path']}{flag} |")
    if len(g1) != len(g3):
        print(f"\nnode count differs: {len(g1)} vs {len(g3)}")
        bad += 1

    # summary counts by (op, path)
    from collections import Counter
    c1 = Counter((r["op"], r["path"]) for r in g1)
    c3 = Counter((r["op"], r["path"]) for r in g3)
    print()
    print("| op | path | nodes (1 slot) | nodes (3 slots) |")
    print("|---|---|---:|---:|")
    for k in sorted(set(c1) | set(c3)):
        print(f"| {k[0]} | {k[1]} | {c1.get(k, 0)} | {c3.get(k, 0)} |")
    print()
    print(f"path changes / structural differences: {bad}")
    return 0 if bad == 0 else 1


sys.exit(main())
