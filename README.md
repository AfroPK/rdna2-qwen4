<p align="center">
  <img src=".github/assets/header.png" alt="RDNA2 QWEN4 100TPS: 100+ tok/s · 128k ctx · rx 6750 xt" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/%7B%20local%20ai%20%7D-D6246E?style=for-the-badge&labelColor=0B0608" alt="{ local ai }">
  <img src="https://img.shields.io/badge/AMD%20RDNA2%20%C2%B7%20Vulkan-0B0608?style=for-the-badge&labelColor=0B0608" alt="AMD RDNA2 · Vulkan">
  <img src="https://img.shields.io/badge/Qwen4--35B--A3B%20%C2%B7%20128K-0B0608?style=for-the-badge&labelColor=0B0608" alt="Qwen4-35B-A3B · 128K">
  <img src="https://img.shields.io/badge/status-verified-D6246E?style=for-the-badge&labelColor=0B0608" alt="status: verified">
</p>

<p><img src=".github/assets/section-about.png" alt="01 About" width="100%"></p>

**`{ rdna2-qwen4-100tps }`**: Guide, patch, scripts, benchmarks, and harness configs to run **Qwen4-35B-A3B** (`ISTA GSQ-RCO IQ3_XXS`) at **100+ tok/s decode** with a full **128K (`131,072`) context window** on a 12 GB AMD RDNA2 GPU.

I put this together after testing every December 2026 inference engine I could build on my RX 6750 XT (`gfx1031`). Mainline `llama.cpp` ROCm (`b13171`) and `PolyStrata` HIP topped out around 48–54 tok/s on code at 128K; switching to `RustingStrata` on Vulkan with float GEMM (`STRATA_VK_DP4=0`), host-RAM KV (`STRATA_KV_HOST=all`), a smaller prefill chunk, MTP-5 + suffix/ngram drafting, and a 1-line WDDM VRAM headroom patch pushed unseen code past **100 tok/s** with a verified **113,907-token** needle pass. Every step below has a verification gate so either a human or a coding agent can reproduce it end to end.

> [!NOTE]
> Tested on Windows 11 Pro (`26200`) · AMD Adrenalin `26.11.2` (driver `32.0.21045.29003`) · RX 6750 XT 12 GB (`gfx1031`, 432 GB/s, PCIe Gen4 x16) · Ryzen 7 5700X (8C/16T Zen 3) · 32 GB DDR4-3200 · `rustc 1.100.1` · `RustingStrata` `ca1ec6f` + [`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch). Measured with Windows `dwm.exe` holding ~1.2 GiB VRAM (2 virtual displays); a clean desktop after reboot leaves room for ~700–900 more GPU experts.

### Measured speed at 128K context (`--ctx 131072`)

All runs use zero-repetition **unseen** prompts after an unrelated warmup ([`benchmarks/verify_128k.py`](benchmarks/verify_128k.py) · [`benchmarks/bench_fresh.py`](benchmarks/bench_fresh.py)).

| Profile (`RustingStrata` Vulkan) | 14K `high` Stress | Live Harnesses (`high`, 11K–24K) | Unseen Code (`temp=0` / `0.6`) | Unseen `prose_raft` | 113,907-tok NIAH | 14K / 114K Prefill | Cold Load |
|---|---:|---:|---:|---:|---|---:|---:|
| **`balanced`** *(default via `llama-swap`: `chunk 512`, `--mtp 3`, `--presence-penalty 0.0`, `--dry-multiplier 0.8 --dry-allowed-length 3`, `--tail-skip 7`)* | **64.4 tok/s** *(2.5K tok, 0 loops)* | **72.1–93.3 tok/s** *(all 5 pass)* | **93.6–106.2 / 91.9–97.7 tok/s** | **72.5–77.0 tok/s** | **PASS** (51–55 tok/s) | **415–429 / 148–261 tok/s** | **7 s** |
| **`fast-prefill`** (`chunk 1024`, `--mtp 3`, KV staging ON, `--presence-penalty 0.0`, DRY, `--tail-skip 7`) | **65.7 tok/s** | — | **86.2–102.5 / 77.9 tok/s** | **77.0–77.3 tok/s** | **PASS** (51–55 tok/s) | **579 / 261.0 tok/s** | **7 s** |
| **`max-decode`** (`chunk 512`, `STRATA_HA_NO_STAGE=1`, `--tail-skip 7`) | — | — | **95.6–105.9 tok/s** | **72.5–75.7 tok/s** | **PASS** (55.4 tok/s) | 411 / 148.1 tok/s | **7 s** |
| **`strict-lossless`** (`chunk 1024`, KV staging ON, full 8/8 routing) | — | — | **91.4–94.2 tok/s** | **66.1 tok/s** | **PASS** (51.1 tok/s) | **579 / 261.0 tok/s** | **7 s** |

Verified live at `reasoning_effort: high` across all 5 harnesses (zero loops, thinking active): **Pi** `72.1 tok/s` (`14.9K`, 28 tools), **opencode** `90.3–91.4 tok/s` (`15.2K`, 12 tools), **Hermes** `72.5 tok/s` (`24.2K`, 32 tools), **omp** `93.3 tok/s` (`10.7K`, 11 tools; `99.5 tok/s` @ 3.1K), and **Claude Code** `90.6–92.0 tok/s` (`20.4K`, 23 tools via `/v1/messages`). Warm repeated code peaks at **110.3–131.1 tok/s**.

### Engine comparison on the same card (128K · `ISTA GSQ-RCO IQ3_XXS`)

Full engine notes (including ruled-out CUDA/RDNA4/Arc builds) live in [`docs/ENGINE-RESEARCH.md`](docs/ENGINE-RESEARCH.md), and every A/B run is logged in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Engine (Dec 2026) | Backend | Unseen Code (`lru` / `json`) | Unseen Prose | NIAH (Depth · pp / tg) | Summary |
|---|---|---:|---:|---|---|
| **`RustingStrata main` (`ca1ec6f`, tuned)** | **Windows Vulkan** | **96.9 / 102.5 tok/s** | **77.0 tok/s** | **114K PASS** (261 / 51–55) | **~2× faster.** Float GEMM + host KV + ~7,000–7,365 GPU experts (96–98% hit) + MTP-5 + suffix/ngram. |
| `PolyStrata v0.2.20-poly.13` | Windows HIP (`hip-rdna2`, ROCm 10.2) | 53.8 / 53.8 tok/s | 41.5 tok/s | **6K PASS** (784 / 41.3) | BasinKV holds 128K KV in 122–134 MiB VRAM, but HIP decode is ~1.9× slower than tuned Vulkan. |
| `RustingStrata main` (`ca1ec6f`) | Windows HIP (ROCm 10.2) | 50.2 tok/s | 43.0 tok/s | — | WDDM HIP rejects `STRATA_KV_HOST=all` (UVA address mismatch) and trails Vulkan `DP4=0` by ~80%. |
| `llama.cpp b13171` | Windows ROCm 10.0 + TheRock 10.2 DLLs | 47.7–49.5 / 46.0–48.4 tok/s | 34.0–36.2 tok/s | **8.8K PASS** (781 / 32.6) | Solid fallback (`ncmoe 28–30`), ~2× slower decode than tuned Vulkan and drops to ~29–33 tok/s deep. |
| `ik_llama.cpp main` (`528fc2a`) | WSL2 ROCm `gfx1031` (`librocdxg`) | 16.4 tok/s | 12.6 tok/s | — | Builds cleanly with [`patches/ik_llama-rocm-gfx1031.patch`](patches/ik_llama-rocm-gfx1031.patch), bottlenecked by WSL2 PM4 + `/mnt/c` PLE I/O. |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | PolyStrata HIP & RustingStrata Vulkan | 43.3–46.4 tok/s | 33.5–42.5 tok/s | — | Slower than MTP on 12 GB: 400–659 MiB draft model evicts ~500 GPU experts and multiplies CPU misses. |

<p><img src=".github/assets/section-why-it-works.png" alt="02 Why it works" width="100%"></p>

Each setting below was isolated with A/B runs on the RX 6750 XT ([`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)):

| | Knob / Change | Measured Effect | Why It Matters on RDNA2 (`gfx1031`) |
|---|---|---|---|
| ⚡ | **`STRATA_VK_DP4=0`** | **+28% decode** (warm `86.4 -> 110.3`, prose `56 -> 65.5`) | AMD's Windows Vulkan driver advertises `VK_KHR_shader_integer_dot_product`, making `RustingStrata` default to int8 DP4a GEMM. On `gfx1031`, FP16/float GEMM is much faster. |
| 🧠 | **`STRATA_KV_HOST=all`** | **+650 GPU experts** · flat 6K->48K decode (`46.6 -> 46.7`) | Added in `RustingStrata` PR #372. Moves Qwen4's 720 MiB 128K `q4` KV to host GTT RAM. Qwen4 only has 10 sparse QSA attention layers (2 KV heads, top-512), so PCIe 4.0 x16 reads cost almost nothing. |
| 📦 | **`--chunk 512` + `--mtp 3`** (vs `--chunk 4096` / `--mtp 5`) | **+700–880 GPU experts** (`7,158 / 10,496`) · **+50% faster 14K thinking** | Default `--chunk 4096` holds **1,142 MiB** of prefill scratch; `--chunk 512` cuts that to **214 MiB** (+125 more experts than `chunk 1024`), and `--mtp 3` frees +53 more experts while avoiding excess CPU expert misses on partially-resident MoE verify passes. Keep default `STRATA_MTP_ADAPT=1` (`=0` slows 14K thinking from `71 -> 45 tok/s`). |
| 🎯 | **`STRATA_VK_NO_COOP=1` · `NO_TQ=1` · `PRIORITY=high` · `NO_PAGEOUT=1` · `MOE_PREFETCH=1`** | **+15–25%** on prose and 6K depth | Skips slower cooperative-matrix and async transfer-queue sync on Windows AMD Vulkan, stops OS working-set trimming, and prefetches next-layer MoE weights into RDNA2's **96 MB Infinity Cache**. |
| 🧭 | **`--reasoning-effort high --temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3`** | **48.0 -> 64.4 tok/s** @ 14K stress · **72–93 tok/s** across all 5 harnesses (0 loops) | `presence=1.5` fires on every token, clones 1 MB logits per verify row, and clashes with MTP drafts. Replacing it with `presence=0.0` + **DRY (`0.8 / 1.75 / 3`)** skips the penalty clone on non-repeating tokens (full speed + high MTP acceptance) while killing any 3+ token loop exponentially. *(Avoid `--think-temp 0`: `verify_greedy` skips all penalties when `temp <= 0`, which caused a 32K greedy loop on `opencode`'s 15K prompt!)* |
| 🚀 | **`--mtp 3 --spec-type suffix,ngram-simple`** | **66–84% acceptance** · **~2× faster** than DFlash2 | Uses Qwen4's embedded MTP head (`blk.40`, zero extra draft VRAM) cascaded with suffix-tree + n-gram lookup. On 12 GB partial-offload MoE, `--mtp 3` beats `--mtp 5` on both 14K thinking (`69.4` vs `62.2 tok/s`) and code (`99–106` vs `90 tok/s`). |
| 🔧 | **`--fast-cpu` + `--tail-skip 7`** | `--fast-cpu`: **+8–23%** code · `--tail-skip 7`: **+6–11%** (`91.4 -> 102.5`) | `--fast-cpu` runs Q8_K AVX2 SIMD on Zen 3 for the 2–4% CPU expert misses. `--tail-skip 7` drops only the lowest-weight 8th expert if it misses VRAM (<0.4% routed weight; passes 114K NIAH, tools, thinking). Drop `--tail-skip 7` for strict 8/8 routing (`strict-lossless`). |
| 🛡️ | **[`rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch)** | **0 / N cold OOMs** across startup and 114K prompts | On Windows WDDM, `--vram-margin` breaks under `VK_EXT_memory_budget` when `dwm.exe` holds reclaimable VRAM, while omitting it skipped subtracting `lazy_scratch`, leaving 0 MiB for the first 96 KB–2 MiB runtime alloc. Always reserving `lazy_scratch + 128 MiB` prevents OOMs while auto-scaling experts to free VRAM. |

> [!WARNING]
> **Skip `--kv q2`, `--kv turbo*`, `--prefill-cpu`, and `--think-temp 0` on RDNA2 Vulkan:**
> - `--kv q2` introduced minor token corruption on 8.8K NIAH (`"LS7-trees"` instead of `"LSM-trees"`). Stay on **`--kv q4`** (clean 114K NIAH pass).
> - `--kv turbo*` is disabled upstream on Vulkan (`src/vulkan/mod.rs:401` — wrong text and 64 KB shared memory).
> - `--prefill-cpu` slowed 6K prefill from 602 to 506 tok/s on Ryzen 7 5700X + RX 6750 XT.
> - `--think-temp 0` routes `<think>` through `verify_greedy` which skips all repetition/DRY penalties, causing 32K-token repetition loops on some long agent system prompts (reproduced on `opencode` at 15.2K tokens). Use `--temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3` instead!

<p><img src=".github/assets/section-setup.png" alt="03 Setup" width="100%"></p>

**Needs:** Windows 11 · AMD RDNA2 discrete GPU (12 GB+ recommended; see Notes for 8 GB / 16 GB) · Current Adrenalin driver with Vulkan 1.3 · 32 GB system RAM · Git · Rust (`rustup` + MSVC C++ Build Tools) · Python 3.10+ · Hugging Face CLI (`pip install -U huggingface-hub`).

### 1. Download the split model (shard 1 + PLE shard 2)

Qwen4-35B-A3B keeps its `10.73 GiB` per-layer token embedding (PLE) table in shard 2. This pairs **ISTA-DASLab GSQ-RCO `IQ3_XXS`** (`14.47 GiB`, 3.25 bpw, 100.2% of BF16 task average per ISTA) with **Unsloth's `IQ4_NL` PLE shard 2** (`10.73 GiB`) and hardlinks them together:

```powershell
.\scripts\download-model.ps1 -ModelsDir C:\models
```

> [!TIP]
> Download the two shards sequentially (the script does this). Running two `hf download` processes at once hits `hf_xet` cache-lock stalls.

**Verify:**
```powershell
Get-Item C:\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF\*.gguf | Select-Object Name, Length
```
Both `...-00001-of-00002.gguf` (~15.5 GB) and `...-00002-of-00002.gguf` (~11.5 GB) must be present.

### 2. Build patched `RustingStrata` natively

Checks out verified commit `ca1ec6f` (PR #372 Vulkan `STRATA_KV_HOST=all`), applies [`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch), and compiles with `RUSTFLAGS="-C target-cpu=native"` (~4 min LTO release build):

```powershell
.\scripts\build-rustingstrata.ps1 -InstallDir C:\Tools\rustingstrata-main
```

**Verify:**
```powershell
C:\Tools\rustingstrata-main\target\release\rustingstrata.exe --version
```

### 3. Start the 128K server

```powershell
.\scripts\serve-qwen4-128k.ps1                           # balanced (default): ~69-74 @ 14K high, ~99-106 code, 429 pp @ 14K
.\scripts\serve-qwen4-128k.ps1 -Profile fast-prefill     # chunk 1024:         579 pp @ 14K, 261 pp @ 114K
.\scripts\serve-qwen4-128k.ps1 -Profile strict-lossless  # full 8/8 routing:   ~91-94 code, 261 pp @ 114K
.\scripts\serve-qwen4-128k.ps1 -Profile max-decode       # chunk 512 NO_STAGE: ~96-106 code, 148 pp @ 114K
```

**Verify:** Startup takes ~7 s and prints `~7000+ of 10496 experts on the GPU`; `curl -s http://127.0.0.1:8080/health` returns HTTP `200`.

### 4. Benchmark and verify 114K needle retrieval

```powershell
# Unseen + warm speed check (~30 s)
python .\benchmarks\verify_128k.py --url http://127.0.0.1:8080

# Full check: unseen + warm + 113,907-tok NIAH + thinking + OpenAI tools + Anthropic /v1/messages (~8 min)
python .\benchmarks\verify_128k.py --url http://127.0.0.1:8080 --full
```

<p><img src=".github/assets/section-harnesses.png" alt="04 Harnesses" width="100%"></p>

All five coding harnesses route through a single local `llama-swap` endpoint on `http://127.0.0.1:8080`. Sanitized drop-in configs live in [`configs/`](configs/):

| Target | Template | Key Compatibility Details |
|---|---|---|
| **`llama-swap`** | [`configs/llama-swap.yaml`](configs/llama-swap.yaml) | Uses native `env:` list + `checkEndpoint: /health` for the single tuned 128K entry (`qwen4-35b-iq3xxs-local`). |
| **Pi** | [`configs/harnesses/pi-models.json`](configs/harnesses/pi-models.json) | Set `"contextWindow": 131072`, `"reasoning_effort": { "$var": "thinking.effort", "omitWhenOff": true }` + `thinkingLevelMap` (`high` default in `settings.json`). |
| **opencode** | [`configs/harnesses/opencode.jsonc`](configs/harnesses/opencode.jsonc) | Set `"limit": { "context": 131072, "output": 32768 }` and `"options": { "reasoning_effort": "high" }` under `provider.llamaswap.models`. |
| **Hermes** | [`configs/harnesses/hermes-config.yaml`](configs/harnesses/hermes-config.yaml) | Set `context_length: 131072` under `providers.llamaswap.models` and `agent.reasoning_effort: high` + `reasoning_overrides`. |
| **omp** (`oh-my-pi`) | [`configs/harnesses/omp-models.yml`](configs/harnesses/omp-models.yml) | **Required:** switch `api: openai-responses` -> **`api: openai-completions`** (`RustingStrata` serves `/v1/chat/completions` and `/v1/messages`, not `/v1/responses`) and set `defaultThinkingLevel: high` in `config.yml`. |
| **Claude Code** | [`configs/harnesses/claude-qwen4.cmd`](configs/harnesses/claude-qwen4.cmd) | Sets `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`, and `CLAUDE_CODE_EFFORT_LEVEL=high` against `RustingStrata`'s native `/v1/messages` translator. |

<p><img src=".github/assets/section-agent-checklist.png" alt="05 Agent checklist" width="100%"></p>

If you are an autonomous coding agent setting this up on a Windows RDNA2 machine, run these gates in order and stop on any failure:

| Gate | Command | Pass Condition |
|---|---|---|
| **G1 · Split GGUF** | `Get-Item C:\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF\*.gguf \| Select Name,Length` | Shard 1 (~15.5 GB) and hardlinked shard 2 (~11.5 GB) present |
| **G2 · Patched binary** | `C:\Tools\rustingstrata-main\target\release\rustingstrata.exe --version` | Exit `0` after `git apply` of [`rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch) |
| **G3 · Server health** | `(Invoke-WebRequest http://127.0.0.1:8080/health -UseBasicParsing).StatusCode` | HTTP `200`, ~7,000+ GPU experts logged, 0 OOMs |
| **G4 · Unseen speed** | `python .\benchmarks\verify_128k.py --url http://127.0.0.1:8080` | `code_lru` / `code_json` ~90–105 tok/s, `prose_raft` ~70–78 tok/s |
| **G5 · 114K NIAH + APIs** | `python .\benchmarks\verify_128k.py --url http://127.0.0.1:8080 --full` | `niah_114k PASS=True`, `think_low`, `tool_call`, `anthropic_messages` all `OK=True` |
| **G6 · Harness smoke** | Test `/v1/chat/completions`, `/v1/messages`, and `omp` (`api: openai-completions`) via `:8080` | All return HTTP `200` with clean completions |

### Fast troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Agentic `high` thinking stuck at ~40–48 tok/s at 13K+ context | `--presence-penalty 1.5` clashes with MTP drafts + clones 1 MB logits per verify row, and `--mtp 5` triggers extra CPU misses | Pass **`--chunk 512 --mtp 3 --reasoning-effort high --temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3`** (keeps default `STRATA_MTP_ADAPT=1`) -> jumps to **64.4 tok/s** @ 14K stress and **72–93 tok/s** live across all 5 harnesses (0 loops) |
| Model enters a 32K-token thinking loop on a long agent prompt | `--think-temp 0` bypasses all penalties in `verify_greedy` (`src/gpu_model.rs:4236`) | Remove `--think-temp 0`; use sampled `--temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3` |
| Decode stuck at ~55–60 tok/s | Default `--chunk 4096` eating 1,142 MiB VRAM, or `STRATA_VK_DP4=0` unset | Pass `--chunk 512` (or `1024`) and verify `STRATA_VK_DP4=0` is in the server's environment |
| `allocate 98304` or `2097152 bytes: A device memory allocation has failed` on request 1 | Unpatched `RustingStrata` filling VRAM to 0 MiB free on WDDM | Apply [`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch) and rebuild |
| `out of memory: ... would cut into the N MiB --vram-margin` | Passing `--vram-margin` turns on strict `VK_EXT_memory_budget` floor checks against `dwm.exe` | Omit `--vram-margin` and rely on the headroom patch instead |
| `omp` returns 404 or fails against `llama-swap` | `~/.omp/agent/models.yml` still uses `api: openai-responses` | Switch `api:` to `openai-completions` and restart `omp` |
| 114K prefill takes ~13 min instead of ~7 min | `STRATA_HA_NO_STAGE=1` + `--chunk 512` (`max-decode`) | Switch back to `-Profile balanced` (`--chunk 1024`, KV staging ON) |
| Minor typos on long NIAH (e.g. `LS7-trees`) | `--kv q2` quantization loss | Use `--kv q4` |

<p><img src=".github/assets/section-notes.png" alt="06 Notes" width="100%"></p>

- **16 GB RDNA2 (RX 6800 / 6800 XT / 6900 XT / 6950 XT):** Use the same config — `RustingStrata` automatically scales up to ~9,800–10,496 / 10,496 GPU experts, clearing 100–120+ tok/s even with `-Profile strict-lossless`.
- **8 GB RDNA2 (RX 6600 / 6600 XT / 6650 XT):** Use `--chunk 512` with `STRATA_KV_HOST=all` and a smaller quant (`ISTA IQ2_S` 12.47 GiB or `Unsloth UD-IQ2_XXS` 11.06 GiB) so more experts stay in VRAM.
- **Desktop VRAM:** Virtual display adapters (e.g. Parsec) and heavy browser tabs shrink free VRAM on Windows. Rebooting to a clean desktop (~350 MiB `dwm.exe`) automatically adds ~750 GPU experts without changing any flags.
- **Linux (Mesa RADV):** All `STRATA_*` env vars apply on Linux Vulkan too; the WDDM headroom patch is usually unnecessary on RADV.
- **Repo layout:** [`patches/`](patches/) · [`scripts/`](scripts/) · [`benchmarks/`](benchmarks/) · [`configs/`](configs/) · [`docs/ENGINE-RESEARCH.md`](docs/ENGINE-RESEARCH.md).
- **Credits & license:** [RustingStrata](https://github.com/RustingStudio/RustingStrata) · [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [llama-swap](https://github.com/mostlygeek/llama-swap) · [PolyStrata](https://github.com/simplexai-labs/PolyStrata) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · Guide, patches, and scripts released under the [MIT License](LICENSE).

<p align="center">
  <img src=".github/assets/footer.png" alt="play games · make games" width="100%">
</p>
