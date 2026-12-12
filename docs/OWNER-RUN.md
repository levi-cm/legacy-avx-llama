# First run on the four-socket Linux box

## 1. Prepare the checkout and model

Use the four-socket Xeon E5-4650 box with 1 TB RAM, running 64-bit Debian 12/13 or Ubuntu 22.04/24.04. You need Bash, Git, Python 3, a sudo-capable account, access to the private repository and the distro's apt repositories, and curl for the server checks. The probe runs before apt, so have `numactl` and `dmidecode` installed for the first topology and DIMM readings.

Allow about 3 GB of free disk for the build and kit, plus space for the model. The first DeepSeek V4.1 Flash configuration uses roughly 298 GB for the GGUF (MXFP4 routed experts, Q8 for the rest) and 203 GB for the MXFP8 Engram table. Keep the numbered model shards together and pass the first shard as the model path.

Copy the clone URL from the private repository and substitute it below. Run the remaining commands from the checkout.

```bash
git clone --depth 1 '<private-clone-url>' legacy-avx-llama
cd legacy-avx-llama
```

## 2. Save the system information

Before anything else, save the machine's full hardware and RAM configuration as one JSON file. The script only reads: it changes nothing and installs nothing, and takes under a minute. Run it with sudo, because DIMM slots, the BMC sensors and event log and the kernel log need root.

```bash
sudo bash kit/sysinfo.sh
```

It prints a short summary (CPU, NUMA nodes, RAM, DIMM slots and speed, ECC, ECC error counts, known-bad settings) and writes `sysinfo-<host>-<time>.json` into the checkout. The file keeps serial numbers and the host name. To get a copy you can share, run `sudo bash kit/sysinfo.sh --redact`, and attach that file to the field report in step 6. `dmidecode`, `lshw`, `ipmitool`, `edac-util` and `lm-sensors` add detail when installed; each missing tool is recorded as such.

## 3. Run the field kit

Preview the commands, then run the kit. The preview ends with `Dry run finished: nothing was executed, no file was written.` The live run can prompt for sudo. The `--yes` flag approves apt installation of the build tools, NumPy and numactl.

```bash
bash kit/run.sh --yes --dry-run
bash kit/run.sh --yes
```

Use this in place of the live command above to include real-model benchmarks for a model that loads directly from its GGUF path. Substitute a readable path. For a DeepSeek release with a separate Engram table, use the standard kit run and pass the table to the server in step 5. The benchmark only accepts the main model path.

```bash
bash kit/run.sh --yes --model '/path/to/model.gguf'
```

| Console stage | What to look for |
|---|---|
| `[1/9] probe` | Four sockets and four NUMA nodes, about 256 GB per node. The report lists detected DIMM speeds and BIOS/kernel settings with suggested fixes. |
| `[2/9] deps` | Apt installs the dependencies or the stage gives a reason for `SKIP`. |
| `[3/9] build` | The Sandy Bridge build puts the tools in `build-kit/bin`. |
| `[4/9] scan` | A count of binaries clean, or a disassembly warning or failure. |
| `[5/9] tests` | Look for `test-quantize-fns ok`, `CPU-vs-reference suite via scripts/tbo.sh --native-subset ok` and the quick gate result. |
| `[6/9] tune` | `report/profile.json written`. The kit copies the profile to `kit/profile.json` for serving. |
| `[7/9] bench` | Tiny-model smoke, NUMA self-check and per-op profiles. With a real model, compare prompt processing (pp) and token generation (tg), in tokens/s, across thread counts in `report/bench/{default,interleave,node0}.md`. A model larger than one node's RAM can fail the node-0 run. |
| `[8/9] server` | Writes the LAN address, port and key to private `kit/server.env` (mode 600). Start the server yourself in step 5. |
| `[9/9] report` | The final `Report:` and `Upload:` lines give the Markdown and archive paths. |

## 4. Check the report before serving

Open `report/REPORT.md`. Start with the stage table and **NUMA self-checks**. Each self-check cites its log. The dedicated tiny-model run is in `report/numa-check.log`. A successful four-node run prints these lines with the counts and barrier mode for that run.

```text
NUMA-CHECK OK threads: --numa replicate, 32 thread(s) on node(s) 0,1,2,3 of 4, per node 8/8/8/8; pinned ok 32, wrong node 0, pin failed 0; barrier hier (one group per node)
NUMA-CHECK OK placement: … mbind failed 0; sampled … page(s): … on their node, 0 on another node …
```

The first line checks worker affinity. The second samples pages of bound regions to check where Linux placed them. A missing line leaves that check unverified. Read WARN rows even when the kit exits 0. A NUMA self-check can report `FAIL` while the bench stage reports `WARN`. Exit 1 means a stage failed, 2 means invalid usage or setup, and 3 means the build failed and stages 4–8 were skipped. Resolve build, ISA scan or correctness failures before starting the server.

| Message fragment | What to do |
|---|---|
| `Only 1 NUMA node is visible` | Check BIOS node interleaving and the kernel's `numa=off` setting. The target should expose one node per socket. |
| `kernel.numa_balancing=1` | The automatic balancer can add page faults and migrate pages. Review the probe's fix before using the benchmark results. |
| `NUMA-CHECK WARN affinity` or `NUMA-CHECK FAIL pin` | Check the allowed CPU and memory-node lists in the probe. Run from a session whose cpuset includes all four nodes and repeat the kit. |
| `threads not a multiple of the node count` | The least-staffed node limits progress. Check the detected nodes and the selected thread count. |
| `NUMA-CHECK WARN placement: move_pages query failed` | The kernel denied or failed the page query. Check the error in the cited log and whether the session permits querying its own pages. |
| `NUMA-CHECK FAIL placement` | Inspect `mbind failed`, pages on another node and the node pair in the log. Check free memory per node and the process's allowed memory nodes. |
| `cmake configure failed` | Find the first error in `report/logs/03-build.log` and check the dependencies. |
| `binaries contain forbidden instructions` or `no disassembler` | Check `report/logs/04-scan.log`. Report the offending binary and instruction, or install objdump and rerun if the scan could not run. `only the reviewed dr_flac lzcnt` is the kit's specific scan exception. |
| `test-quantize-fns FAILED` or `scripts/tbo.sh --native-subset FAILED` | Include `report/logs/05-tests.log` in the field report. |
| `no LAN IPv4 found` | The generated config binds to loopback. Set `LLAMA_HOST` in `kit/server.env` to the box's LAN address before starting it. |

## 5. Serve one model

Choose **one** foreground launch and substitute local model paths. Stop it with Ctrl+C before switching models or options. `--numa replicate` replicates eligible dense weights and row-shards routed experts across the four NUMA nodes. The wrapper reads the tuning profile when present and uses Q8_0 K/V caches. Keep port 8080 restricted to your LAN and share the key only with trusted clients.

**DeepSeek V4.1 Flash, separate Engram table.** Omit the `--ple` argument and its path if the release includes the table in the model shards.

```bash
bash kit/serve.sh '/path/to/DeepSeek-V4.1-Flash.gguf' --numa replicate --ple '/path/to/Engram.gguf_file'
```

**GLM-5.3.** This example allows three concurrent requests. You can use `-np 3 --kv-unified` for DeepSeek too. Both the four-slot server default and this explicit three-slot setup share the 131072-token pool from `kit/server.env`. One active request can use the available context, up to the model's limit.

```bash
bash kit/serve.sh '/path/to/GLM-5.3.gguf' --numa replicate -np 3 --kv-unified
```

**Optional speculative decoding.** Start with one stream. DeepSeek needs a matching DSpark drafter. GLM can use its own NextN/MTP weights when present in the GGUF. The target model verifies proposed tokens.

```bash
bash kit/serve.sh '/path/to/DeepSeek-V4.1-Flash.gguf' --numa replicate --ple '/path/to/Engram.gguf_file' -np 1 --spec-type draft-dspark -md '/path/to/DSpark.gguf' --spec-draft-n-max 3 --spec-draft-p-min 0.5
bash kit/serve.sh '/path/to/GLM-5.3.gguf' --numa replicate -np 1 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.5
```

If DeepSeek reports `DSpark draft has no confidence head`, use `--spec-draft-p-min 0` for that drafter.

The wrapper prints `serve: … on <lan-address>:8080` before loading finishes. In a second Bash shell in the checkout, check readiness and the authenticated model list. The header goes to curl on standard input.

```bash
. kit/server.env
curl -fsS "http://${LLAMA_HOST}:${LLAMA_PORT}/health"
curl -fsS -H @- "http://${LLAMA_HOST}:${LLAMA_PORT}/v1/models" <<<"Authorization: Bearer ${LLAMA_API_KEY}"
```

While loading, health can return HTTP 503. When ready, expect `{"status":"ok"}` and a model ID in the list. Configure your LAN client's OpenAI base URL as `http://<lan-address>:8080/v1` and its API key from the private env file. An HTTP 401 on the model list means the bearer key is missing or incorrect.

## 6. Send the field report

Review `report/REPORT.md` and the archive contents for site-specific paths or identifiers. Paste the Markdown into a **private repository issue** titled `Field report: <machine-label>` and attach `report/report.tar.gz` if generated, plus the redacted `sysinfo-*.json` from step 2. Include the model, quantization, launch flags and any server startup or NUMA warnings, with local identifiers removed. Send the report even if a stage failed. If the kit says redaction could not run, restore Python 3 and rerun before sharing. Keep `kit/server.env` and the client key private.
