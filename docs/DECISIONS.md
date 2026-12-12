# Owner decisions (2026-12-10, Q&A in thread)

| # | Topic | Decision |
|---|---|---|
| D1 | Workload | 1–3 parallel streams; 80% single stream → optimize batch-1 TG |
| D2 | Context | 128K–256K must stay fast |
| D3 | Quant | floor Q4. Mixed: routed experts Q4–Q6, rest Q8. Q6/Q8 profiles in scope |
| D4 | Formats | load normal GGUF, repack in RAM at load to SNB layout (optional disk cache) |
| D5 | Target access | owner of server has root/sudo + BIOS; DDR3-1333 (≈170.6 GB/s theor.); Debian/Ubuntu |
| D6 | Autotune | quick on first start (~5 min) + optional `--tune deep` (30–60 min); saves profile |
| D7 | Interface | OpenAI-compatible server (llama-server style) |
| D8 | Quality | lossless speedups (MTP/spec, NUMA, kernels) + KV cache Q8 allowed |
| D9 | Base | research decides |
| D10 | Dev models | very small only: < 4B, < 1B fine; no full big models on dev machines |
| D11 | Models | support all GGUF model archs llama.cpp supports; DeepSeek V4.1 Flash = first optimization target; GLM-5.3 matters too |
| D12 | Testing | nobody here has the server. Server owner (another person) runs tests himself → ship a self-contained test/tune/report kit |
| D13 | M1 | runs correctly on target, AVX1-clean, NUMA-aware load, basic kernels + autotune |
| D14 | Swarm | as many DeepSeek V4.1 Flash (max) lanes as useful; PCAlina can take 15–20 if orchestrated; orchestrator = Claude Opus 5.5 high |
| D15 | NUMA | "smart routing" across the 4 CPUs is very important: 256 GB/node, limited inter-socket BW |
| D16 | Hosts | PCAlina: no restart (∴ no WSL there). Linux/WSL work → DESKTOP-PBJLEUE WSL. Agents must clean up resources after WSL/remote use |
| D17 | Target access | remote access to the Cisco box: not sure yet → plan fully offline; field kit first |
| D18 | Delivery | build on the box: one script (apt deps → build `-march=sandybridge` → quick tune → tests → report) |
| D19 | Results | owner gives server owner GitHub access to the private repo; he files results as issue/PR (kit prepares the report text/files) |
| D20 | RAM budget | box ≈95% dedicated to AI → per-node model replication OK (leave ~5% RAM/cores headroom by default) |
| D21 | Upstream | base = mainline llama.cpp snapshot 39e0748 (2026-12-10), NO regular sync. Cherry-pick only what helps (model-arch support, CPU fixes). Drop GPU/other-ISA backends; never add AVX2/AVX-512 paths |
| D22 | Autonomy | auto-merge after gates (SNB scan + QEMU/SDE tests + KLD quality check + Opus review); summary per milestone |
| D23 | Name | keep `legacy-avx-llama`, llama.cpp binary names (llama-server, …) |
| D24 | Pace | ramp: ~6 DeepSeek lanes for setup/baseline → 15–20 once task specs + oracles exist; builds capped so PCAlina's other projects keep running |
| D25 | Server access | nobody here has access to the server; no early probe run. The server owner tests only with the full kit (M1). The kit must still start with a probe step (topology, DIMMs, bandwidth, BIOS/kernel checks) |
| D26 | First model file | **Amended 2026-12-11:** DeepSeek **V4.1** Flash GGUF, MXFP4 routed experts + Q8 for the rest ≈ 298 GB **plus** the 203 GB MXFP8 Engram table ≈ **500 GB** (the earlier "~150 GB" was V4 Flash). Picked by the owner's orchestrator (recommended option, owner asleep, under the owner's standing rule). Placement: dense parts on all 4 nodes, Engram ×1, routed experts ×2 (≈ 0.8 TB, within D20); planner stays general so a model that fits ×4 (e.g. V4 Flash ~150 GB) gets full replication. MXFP4 TG kernel = first kernel priority; K-quants later |
| D27 | Server exposure | LAN use, API key on by default (`llama-server --api-key`); kit generates a key and binds to the LAN interface; configurable |
| D28 | Run hours | lanes may run 24/7, no quota cap; only PCAlina load limits apply (≤2 concurrent compiles at -j4, keep RAM headroom) |
| D29 | PCAlina test load | model runs on PCAlina: only very light models (random-weight tiny same-arch GGUFs, or real models well under 1B, ≈100–500M preferred). Every model run/test/bench there uses 1–2 threads (`-t 1`/`-t 2`, `--threads-batch 2`, test-backend-ops single-threaded). Compiles: ≤2 at once, `-j4` |
| D30 | Dev scope | never download/run full DSV4.1 Flash / GLM-5.3 or any large model on a dev machine; tiny same-arch models only. **Do not optimize disk→RAM streaming, mmap paging or partial offload** — the target holds the whole model in 1 TB RAM; loading must be correct and NUMA-placed, not fast. Target perf comes from estimation (uiCA/llvm-mca SNB, port-0 budgets, roofline/bytes-per-token from `docs/research/target-hardware.md`) + correctness under SDE/QEMU |
| D35 | PCAlina load cap | **2026-12-11, planning thread, after PCAlina's unexpected shutdown (Kernel-Power 41 at 21:19) while it had been at ~99 % CPU (load ~20 on 12 cores) for hours.** This project's total sustained load is ≤ ~8 of 12 cores, leaving ≥ 4 cores and ≥ 4 GB RAM free. Rules: 1 compile at a time (-j4; `snb-build.sh` 1 slot); 2 oracle/test runs at a time (1–2 threads each); 1 full gate run or stacked gate train at a time, run by the orchestrator. Check the load before a build or gate, and wait if load1 > 9. Supersedes the ≤ 2 compiles of D24/D28 until the owner raises it |
| D37 | Visibility | **2026-12-12, owner:** the repository becomes public, so testers with the target hardware (e.g. the Gaovyx channel's Cisco C420 M3) can run the field kit. Replaces the "private repo" rule in AGENTS.md; still never push to an upstream remote, and never commit secrets or personal data. Field reports arrive as public issues, so the kit and `kit/sysinfo.sh --redact` redaction matters. |
| D26-note | Expert placement (orchestrator, engineering) | Implemented as the M2 path: routed experts **row-sharded by node** (node i holds rows R_i of every expert, ×1 RAM, perfect balance; PLAN §2.1, task 032), modelled ≈ 9.2 t/s vs ≈ 7.8 t/s for experts ×2 least-loaded (cost model v2, #10). Experts ×2 stays implemented as the alternative (planner v2, task 024). Flagged to the planning thread; owner can overrule |
