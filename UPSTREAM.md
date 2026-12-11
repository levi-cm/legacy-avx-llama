# Upstream policy

- Base: ggml-org/llama.cpp mainline commit `39e0748` (2026-12-10, "hexagon: vectorize scale loads…"),
  imported as a snapshot (no upstream history).
- Removed: all GPU/accelerator backends (CUDA, HIP, MUSA, Metal, Vulkan, SYCL, OpenCL, CANN,
  Hexagon, WebGPU, zDNN, ZenDNN, OpenVINO, virtgpu, ET, HRX), `.github`, `.devops`, upstream
  agent configs, upstream docs media. Upstream docs → `docs/upstream/`.
- **No regular sync.** This engine targets one CPU family (Sandy Bridge-EP, 4 sockets).
  Cherry-pick an upstream change only when it helps here:
  - new or fixed model architectures / GGUF loading (we support every GGUF arch mainline does);
  - CPU-backend correctness fixes;
  - server/OpenAI API fixes.
  Never pull in AVX2/AVX-512/AMX/ARM-only work for its own sake.
- Cherry-pick method (no shared history): `git -C <mainline clone> format-patch -1 <sha>` →
  `git am -3 --directory=` as needed → resolve → note the upstream sha in the commit message
  (`upstream: <sha>`).
- **Fixed here (was: known upstream issue).** DeepSeek-V4.1-Flash external Engram tables in MXFP8 were
  misread as plain F8_E4M3 (models.md §1.6). The Unsloth file stores 33 bytes per 32 values (1 E8M0
  scale + 32 OCP E4M3) but labels the tensor `GGML_TYPE_F8_E4M3` (43), and it is the only tensor in its
  file, so no GGUF offset/size check fires. Task 005 added `GGML_TYPE_MXFP8` (id 44, block = 1 E8M0 +
  32 E4M3, GET_ROWS only) plus a loader check that re-labels a table whose stored size is exactly 33
  bytes per 32 values. Upstream has the same type id and layout in **ggml-org/llama.cpp#33316**
  ("Support mxfp8 pass-through", open, not merged as of 2026-12-10), so this is not a cherry-pick:
  when it lands, compare the type id, block layout and `GGUF_QUANT_SIZES` and drop our copy if they
  match. Note the loader-side detection (the mislabeled file) is ours; #33316 only makes *newly
  converted* files carry type 44.
- **Local server changes (D27 LAN exposure).** Re-apply or drop these when a server change is cherry-picked:
  - task 013 (#5): `tools/server/server.cpp` `server_prepare_params` refuses a non-loopback bind without an API key
    (`--no-api-key` to override); `common/arg.cpp` `--api-key`/`--api-key-file` strip whitespace, BOM and CRLF.
  - task 078: `tools/server/server-http.cpp` compares API keys in constant time (`api_key_equal_ct`, every key
    checked; upstream uses `std::find` = `std::string ==`, which stops at the first differing byte);
    `tools/server/server.cpp` `server_hostnames_loopback_only` treats `127.x` as loopback only as a dotted IPv4
    literal (a host *name* such as `127.example.com` used to pass as loopback). Upstream candidates, both small.
  - task 079 (request limits): `tools/server/server-context.cpp` `launch_slot_with_task` caps a task's `n_predict`
    by `-n` when `-n >= 0` (upstream: the request's value wins) and clamps `n_probs` to the new
    `common_params::n_probs_max` (`--n-probs-max`, env `LLAMA_ARG_N_PROBS_MAX`, default 20, in `common/arg.cpp`;
    upstream: no cap); the `SERVER_TASK_TYPE_SLOT_GET` handler always uses `slot.to_json(true)` and drops
    `params.generation_prompt` (upstream: prompt + generated text with `LLAMA_SERVER_SLOTS_DEBUG`);
    `common/common.h` `endpoint_slots` defaults to false (upstream: true); the server `-n` help text says it is a cap.
    Re-apply the launch-time clamp if a cherry-pick touches `launch_slot_with_task` or the `n_predict_max` line.
