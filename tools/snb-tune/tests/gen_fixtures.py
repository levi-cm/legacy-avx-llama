#!/usr/bin/env python3
"""Generate the fake sysfs trees used by tests/test_snb_tune.py.

Two fixtures live next to this script, committed as plain files:

  fixtures/sysfs-target   the target box shape: 4 NUMA nodes x 8 physical cores
                          x 2 hardware threads (64 CPUs), QPI ring distances
                          10/20/20/30 (the two diagonals are 2 hops), 256 GiB
                          per node, 4x 20 MiB L3 (80 MiB total).
  fixtures/sysfs-single   one node, 4 cores x 2 threads (8 CPUs), 64 GiB, 8 MiB
                          L3 -- the shape the tool falls back to on dev hosts.

CPU numbering follows the common socket-first Linux layout: CPUs 0..7 are the
primary threads of package 0, 8..15 package 1, ..., 32..39 are the second
thread of package 0, and so on.

usage:
  python gen_fixtures.py            # (re)write the fixtures
  python gen_fixtures.py --check    # verify the committed trees are unchanged
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"


def cpu_list(cpus: list[int]) -> str:
    """sysfs-style cpu list: [0,1,2,5] -> '0-2,5'."""
    cpus = sorted(cpus)
    parts: list[str] = []
    i = 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        parts.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(parts)


def add(files: dict[str, bytes], rel: str, text: str) -> None:
    # Always LF, written binary: fixtures must not pick up CRLF on Windows.
    files[rel] = text.encode("utf-8") + b"\n"


def cache_entry(files: dict[str, bytes], cpu: int, index: int, level: int, kind: str,
                size: str, ways: int, shared: str) -> None:
    base = f"devices/system/cpu/cpu{cpu}/cache/index{index}"
    add(files, f"{base}/level", str(level))
    add(files, f"{base}/type", kind)
    add(files, f"{base}/size", size)
    add(files, f"{base}/coherency_line_size", "64")
    add(files, f"{base}/ways_of_associativity", str(ways))
    add(files, f"{base}/shared_cpu_list", shared)


def tree(nodes: int, cores_per_node: int, threads_per_core: int, mem_kib: int,
         distance: list[list[int]], l3_size: str) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    ncpus = nodes * cores_per_node * threads_per_core
    node_cpus: list[list[int]] = []
    package_of: dict[int, int] = {}
    core_of: dict[int, int] = {}
    siblings: dict[int, list[int]] = {}

    primary = nodes * cores_per_node
    for node in range(nodes):
        cpus: list[int] = []
        for core in range(cores_per_node):
            for t in range(threads_per_core):
                cpu = (node * cores_per_node + core) + t * primary
                cpus.append(cpu)
                package_of[cpu] = node
                core_of[cpu] = core
        # thread_siblings_list needs all CPUs of a core at once
        for core in range(cores_per_node):
            group = [cpus[core * threads_per_core + t] for t in range(threads_per_core)]
            for cpu in group:
                siblings[cpu] = group
        node_cpus.append(sorted(cpus))

    assert len(package_of) == ncpus

    for node, cpus in enumerate(node_cpus):
        base = f"devices/system/node/node{node}"
        add(files, f"{base}/cpulist", cpu_list(cpus))
        add(files, f"{base}/distance", " ".join(str(d) for d in distance[node]))
        add(files, f"{base}/meminfo", f"Node {node} MemTotal:       {mem_kib} kB")

    for cpu in range(ncpus):
        base = f"devices/system/cpu/cpu{cpu}/topology"
        add(files, f"{base}/physical_package_id", str(package_of[cpu]))
        add(files, f"{base}/core_id", str(core_of[cpu]))
        add(files, f"{base}/thread_siblings_list", cpu_list(siblings[cpu]))

    # Cache description: the kernel repeats these directories on every CPU;
    # one CPU per package is enough for the parser (and keeps the fixture small).
    for node, cpus in enumerate(node_cpus):
        cache_cpu = cpus[0]
        pair = cpu_list(siblings[cache_cpu])
        cache_entry(files, cache_cpu, 0, 1, "Data", "32K", 8, pair)
        cache_entry(files, cache_cpu, 1, 1, "Instruction", "32K", 8, pair)
        cache_entry(files, cache_cpu, 2, 2, "Unified", "256K", 8, pair)
        cache_entry(files, cache_cpu, 3, 3, "Unified", l3_size, 20, cpu_list(cpus))
    return files


def target_tree() -> dict[str, bytes]:
    return tree(
        nodes=4,
        cores_per_node=8,
        threads_per_core=2,
        mem_kib=256 * 1024 * 1024,  # 256 GiB per node
        # E5-4650 QPI ring: 0-1-2-3-0 are one hop, the diagonals 0-2 and 1-3 two.
        distance=[
            [10, 20, 20, 30],
            [20, 10, 30, 20],
            [20, 30, 10, 20],
            [30, 20, 20, 10],
        ],
        l3_size="20M",
    )


def single_tree() -> dict[str, bytes]:
    return tree(
        nodes=1,
        cores_per_node=4,
        threads_per_core=2,
        mem_kib=64 * 1024 * 1024,  # 64 GiB
        distance=[[10]],
        l3_size="8M",
    )


TREES = {
    "sysfs-target": target_tree,
    "sysfs-single": single_tree,
}


def write_tree(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in sorted(files.items()):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def check_tree(root: Path, files: dict[str, bytes]) -> list[str]:
    problem: list[str] = []
    actual = {
        str(p.relative_to(root)).replace("\\", "/"): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }
    for rel, data in files.items():
        if rel not in actual:
            problem.append(f"missing: {root.name}/{rel}")
        elif actual[rel] != data:
            problem.append(f"content differs: {root.name}/{rel}")
    for rel in actual:
        if rel not in files:
            problem.append(f"unexpected file: {root.name}/{rel}")
    return problem


def main(argv: list[str]) -> int:
    check = "--check" in argv
    problems: list[str] = []
    for name, builder in TREES.items():
        files = builder()
        root = FIXTURES / name
        if check:
            problems.extend(check_tree(root, files))
        else:
            write_tree(root, files)
            print(f"wrote {root} ({len(files)} files)")
    if problems:
        print("fixtures OUT OF DATE:", file=sys.stderr)
        for p in problems[:40]:
            print(f"  {p}", file=sys.stderr)
        print("run: python tools/snb-tune/tests/gen_fixtures.py", file=sys.stderr)
        return 1
    if check:
        print(f"fixtures up to date ({', '.join(TREES)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
