# First run on the four-socket Linux box

## 1. Prepare the checkout and model

Use the Xeon E5-4650 box with 1 TB RAM, running 64-bit Debian 12/13 or Ubuntu 22.04/24.04. Have Bash, Git, Python 3 (the probe runs before package installation), a sudo-capable account and access to the private repository. Allow about 3 GB of free disk for the build and kit, plus space for the model. The intended DeepSeek V4.1 Flash quant is about 500 GB including its MXFP8 Engram table. Keep all numbered GGUF shards together and use the first shard as the model path.

Copy the clone URL from the private repository and substitute it below. Run the remaining commands from the checkout.

```bash
git clone --depth 1 '<private-clone-url>' legacy-avx-llama
cd legacy-avx-llama
```

## 2. Run the field kit

Preview the commands, then run them. The preview ends with `Dry run finished: nothing was executed, no file was written.` The live run can prompt for sudo. The `--yes` flag approves apt installation of the build tools, NumPy and numactl.

```bash
bash kit/run.sh --yes --dry-run
bash kit/run.sh --yes
```

If you have a complete model that loads from its main GGUF path alone, you can use the following **in place of the second command** to include real-model benchmarks in the same report. Substitute a readable path. For a DeepSeek release with a separate Engram table, use the standard run above and supply the table in step 4. The kit benchmark has no separate-shard argument.

```bash
bash kit/run.sh --yes --model '/path/to/model.gguf'
```

| Console stage | What to look for |
|---|---|
| `[1/9] probe` | Four sockets and four NUMA nodes, about 256 GB per node. The report lists detected DIMM speeds and BIOS/kernel settings with suggested fixes. |
| `[2/9] deps` | Apt installs the dependencies or the stage gives a reason for `SKIP`. |
| `[3/9] build` | The Sandy Bridge build puts the tools in `build-kit/bin`. |
| `[4/9] scan` | A count of binaries clean, or a disassembly warning or failure. |
| `[5/9] tests` | Look for `test-quantize-fns ok`, the CPU-vs-reference suite result and the quick gate result. |
| `[6/9] tune` | `report/profile.json written`. The kit copies the profile to `kit/profile.json` for serving. |
| `[7/9] bench` | Tiny-model smoke, NUMA self-check and per-op profiles. With a real model, compare prompt processing (pp) and token generation (tg), in tokens/s, across the thread counts and memory policies in `report/bench/`. The node-0-only run can exceed one socket's RAM. |
| `[8/9] server` | Writes the LAN address, port and key to private `kit/server.env` (mode 600). Start the server yourself in step 4. |
| `[9/9] report` | The final `Report:` and `Upload:` lines give the Markdown and archive paths. |

## 3. Check the report before serving

Open `report/REPORT.md`. Start with the stage table and **NUMA self-checks**. Each self-check cites its log. The dedicated tiny-model run is in `report/numa-check.log`. For a successful four-node run, expect lines like these (counts and barrier mode vary):

```text
NUMA-CHECK OK threads: --numa replicate, 32 thread(s) on node(s) 0,1,2,3 of 4, per node 8/8/8/8; pinned ok 32, wrong node 0, pin failed 0; barrier hier (one group per node)
NUMA-CHECK OK placement: … mbind failed 0; sampled … page(s): … on their node, 0 on another node …
```

The first line checks worker affinity. The second samples pages of bound regions to check where Linux placed them. A missing line leaves that check unverified. Read WARN rows even when the kit exits 0. Exit 1 means a stage failed, 2 means invalid usage/setup, and 3 means the build failed and stages 4–8 were skipped. Resolve build, ISA scan or correctness failures before starting the server.

| Message fragment | What to do |
|---|---|
| `Only 1 NUMA node is visible` | Check BIOS node interleaving and the kernel's `numa=off` setting. The target should expose one node per socket. |
| `NUMA-CHECK WARN affinity` or `NUMA-CHECK FAIL pin` | Check the allowed CPU and memory-node lists in the probe. Run from a session whose cpuset includes all four nodes and repeat the kit. |
| `NUMA-CHECK WARN placement: move_pages query failed` | The kernel denied or failed the page query. Check the error in the cited log and whether the session permits querying its own pages. |
| `NUMA-CHECK FAIL placement` | Inspect `mbind failed`, pages on another node and the node pair in the log. Check free memory per node and the process's allowed memory nodes. |
| `cmake configure failed` or `binaries contain forbidden instructions` | Inspect `report/logs/03-build.log` or `04-scan.log` in the same directory. Check dependencies or report the offending binary and instruction. A WARN naming `only the reviewed dr_flac lzcnt` identifies the kit's specific scan exception. |
| `test-quantize-fns FAILED` | Include `report/logs/05-tests.log` in the field report and hold off on serving. |
| `no LAN IPv4 found` | The generated config binds to loopback. Set `LLAMA_HOST` in `kit/server.env` to the box's LAN address before starting it. |

## 4. Serve one model

Choose **one** foreground launch and substitute local model paths. Stop it with Ctrl+C before switching models or options. These examples select four-node replication for dense weights. Routed experts are row-sharded. The wrapper reads the tuning profile when present and uses Q8_0 K/V caches.

**DeepSeek V4.1 Flash, separate Engram table.** Omit the `--ple` argument and its path if the release includes the table in the model shards.

```bash
bash kit/serve.sh '/path/to/DeepSeek-V4.1-Flash.gguf' --numa replicate --ple '/path/to/Engram.gguf_file'
```

**GLM-5.3.** This example caps concurrency at three requests sharing the 131072-token pool. With no slot flags the server uses four slots sharing that pool. One active request can use the available context.

```bash
bash kit/serve.sh '/path/to/GLM-5.3.gguf' --numa replicate -np 3 --kv-unified
```

**Optional speculative decoding.** Start with one stream. DeepSeek needs a matching DSpark drafter. GLM can use its own NextN/MTP weights when present in the GGUF. The target model verifies proposed tokens.

```bash
bash kit/serve.sh '/path/to/DeepSeek-V4.1-Flash.gguf' --numa replicate --ple '/path/to/Engram.gguf_file' -np 1 --spec-type draft-dspark -md '/path/to/DSpark.gguf' --spec-draft-n-max 3 --spec-draft-p-min 0.5
bash kit/serve.sh '/path/to/GLM-5.3.gguf' --numa replicate -np 1 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.5
```

The wrapper prints `serve: … on <lan-address>:8080` before loading finishes. In a second Bash shell in the checkout, check readiness and the authenticated model list. The header goes to curl on standard input.

```bash
. kit/server.env
curl -fsS "http://${LLAMA_HOST}:${LLAMA_PORT}/health"
curl -fsS -H @- "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" <<<"Authorization: Bearer ${LLAMA_API_KEY}"
```

While loading, health can return HTTP 503. When ready, expect `{"status":"ok"}` and a model ID in the list. Configure your LAN client's OpenAI base URL as `http://<lan-address>:8080/v1` and its API key from the private env file. An HTTP 401 on the model list means the bearer key is missing or incorrect.

## 5. Send the field report

Review `report/REPORT.md` and the archive contents for site-specific paths or identifiers. Paste the Markdown into a **private repository issue** titled `Field report: <machine-label>` and attach `report/report.tar.gz`. Include the chosen model/quant and which launch you tried. Send the report even if a stage failed. If the kit says redaction could not run, restore Python 3 and rerun before sharing. Keep `kit/server.env` and the client key on the box or with authorized clients.
