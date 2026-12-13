<p align="center">
  <img src=".github/assets/header.png" alt="RDNA2 QWEN4: 100+ tok/s · 128k ctx · rx 6750 xt" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/%7B%20local%20ai%20%7D-D6246E?style=for-the-badge&labelColor=0B0608" alt="{ local ai }">
  <img src="https://img.shields.io/badge/AMD%20RDNA2%20%C2%B7%20Vulkan-0B0608?style=for-the-badge&labelColor=0B0608" alt="AMD RDNA2 · Vulkan">
  <img src="https://img.shields.io/badge/Qwen4--35B--A3B%20%C2%B7%20128K-0B0608?style=for-the-badge&labelColor=0B0608" alt="Qwen4-35B-A3B · 128K">
  <img src="https://img.shields.io/badge/status-verified-D6246E?style=for-the-badge&labelColor=0B0608" alt="status: verified">
</p>

<p><img src=".github/assets/section-about.png" alt="01 About" width="100%"></p>

**`{ rdna2-qwen4 }`**: Guide, patch, scripts, benchmarks, and harness configs to run **Qwen4-35B-A3B** (`ISTA GSQ-RCO IQ3_XXS`) at **119–133+ tok/s sampled code / 82+ tok/s high-reasoning decode** with a full **128K (`131,072`) context window** on a 12 GB AMD RDNA2 GPU.

I put this together after testing every December 2026 inference engine I could build on my RX 6750 XT (`gfx1031`). Mainline `llama.cpp` ROCm (`b13171`) and `PolyStrata` HIP topped out around 48–54 tok/s on code at 128K; switching to `RustingStrata v1.8.4` (`1430b05`) on Vulkan with float GEMM (`STRATA_VK_DP4=0`), **all-VRAM 128K `q4` KV + wave32 AMD `G=4` GQA decode (`4.2–5.1×` faster attention!)**, **8-banked parallel-scan `qsa_select.spv` (`2.9–6.3×` faster)**, **rolling-window shortlist OOB**, `--chunk 512 --mtp 3`, **Vulkan Hyper-Connection kernel fusions** (`-30.4%` GPU barriers), **`moe_gemv_q` `subgroupBallot` dedup + `nsb=2` VGPR preload + `rpw` scaling** (`2.23×` faster down GEMV), **Vulkan 1.3 GPU `topk_rows.spv`**, lossless `STRATA_MTP_SHORT_MAX=96000` (`-36.8%` MTP `lm_head`), graded partial-MoE MTP adaptation, DRY anti-loop sampling, and a WDDM VRAM headroom patch pushed **1K sampled code to 105.8–123.9 tok/s (133.7 peak)**, cut **28K `high`-reasoning step latency by -25.4% (`43.3 → 32.3 ms/step`, 93.3–103.1 tok/s code, 61.6–72.6 tok/s @ 55K `high`)**, and boosted **113,907-token NIAH prefill +45.6% (`148.1 → 215.7 pp/s`, `54.0 tok/s` decode, `0 MiB` WDDM spill)**. Every step below has a verification gate so either a human or a coding agent can reproduce it end to end.

> [!NOTE]
> Tested on Windows 11 Pro (`26200`) · AMD Adrenalin `26.11.2` (driver `32.0.21045.29003`) · RX 6750 XT 12 GB (`gfx1031`, 432 GB/s, PCIe Gen4 x16) · Ryzen 7 5700X (8C/16T Zen 3) · 32 GB DDR4-3200 · `rustc 1.100.1` · `RustingStrata v1.8.4` (`1430b05`) + **[AfroPK/rustingstrata-rdna2-patch](https://github.com/AfroPK/rustingstrata-rdna2-patch)** (mirrored in [`patches/`](patches/)). Measured with Windows `dwm.exe` holding ~0.6–1.2 GiB VRAM; a clean desktop after reboot leaves room for ~500–800 more GPU experts.
>
> Want just the standalone **model-agnostic `RustingStrata` RDNA2 patch** (wave32 `G=4` GQA, 8-banked `qsa_select.spv`, Vulkan HC fusions, `moe_gemv_q` ballot/preload/rpw optimizations, GPU `topk_rows.spv`, WDDM headroom fix, XML tool-call hardening, multi-turn KV cache fix, and Windows/Linux apply scripts for any model)? Grab **[AfroPK/rustingstrata-rdna2-patch](https://github.com/AfroPK/rustingstrata-rdna2-patch)** (upstreamed: **MERGED** **[#404](https://github.com/RustingStudio/RustingStrata/pull/404)**, **[#397](https://github.com/RustingStudio/RustingStrata/pull/397)**, **[#405](https://github.com/RustingStudio/RustingStrata/pull/405)**, **[#423](https://github.com/RustingStudio/RustingStrata/pull/423)**, **[#424](https://github.com/RustingStudio/RustingStrata/pull/424)**; **OPEN** **[#426](https://github.com/RustingStudio/RustingStrata/pull/426)**, **[#427](https://github.com/RustingStudio/RustingStrata/pull/427)**, **[#429](https://github.com/RustingStudio/RustingStrata/pull/429)**, **[#430](https://github.com/RustingStudio/RustingStrata/pull/430)**, and **[#432](https://github.com/RustingStudio/RustingStrata/pull/432)**).

### Measured speed at 128K context (`--ctx 131072`)

Controlled, profile-locked **`seed=42` 1024-token progression** on RX 6750 XT (`6,888 / 10,496` GPU experts, `--temp 0.6 --answer-temp 0.25 --dry-multiplier 0.8 --dry-allowed-length 3`, `0 MiB` WDDM spill):

| Build (`RustingStrata` Vulkan, 128K) | Breakout Code | Space Invaders Code | Raft `high` `<think>` | 3-Prompt Mean | Gain vs `ca1ec6f` |
|---|---:|---:|---:|---:|---:|
| Earlier `ca1ec6f` + `topk_rows` (LTO) | 71.6 tok/s | 87.2 tok/s | 45.5 tok/s | **68.1 tok/s** | — |
| Upstream `v1.8.4` (`1430b05` + 4 PRs, multi-token AVX2 CPU MoE) | 98.8 tok/s | 107.3 tok/s | 76.2 tok/s | **94.1 tok/s** | +38.2% |
| **Patched `v1.8.4` LTO (HC fusions + `moe_gemv_q` ballot/preload/rpw, 143K shortlist)** | **117.9 tok/s** | **131.9 tok/s** | **75.6–82.4 tok/s** | **108.5–110.3 tok/s** | **+59–62%** |
| **Patched `v1.8.4` LTO + `STRATA_MTP_SHORT_MAX=96000` (short-ctx host-KV)** | **119.3 tok/s** | **133.6 tok/s** | **82.4–83.6 tok/s** | **111.8–112.4 tok/s** | **+64.2–65.1%** |

**Deep-context (28K–55K–114K) A/B — why the live 12 GB default uses All-VRAM 128K `q4` KV (`STRATA_KV_HOST` unset, wave32 `G=4` GQA, 8-banked `qsa_select.spv`, rolling shortlist OOB):**

| Config (Native LTO, 128K ctx, `temp=0.6`, DRY `0.8/3`, `seed=42`) | GPU Experts | WDDM VRAM (`Local / NonLocal`) | 1K Code | 28K Code (`ms/step`) | 28K `high` (`ms/step`) | 55K `high` (`ms/step`) | 114K NIAH (`pp / tg`) |
|---|---:|---|---:|---:|---:|---:|---|
| Old Live (`STRATA_KV_HOST=all`, `G=1`, `SLACK=512`) | 6,888 | `10,535 / 856.5 MiB` | 119.3–133.6 | 90.4 (`36.6 ms`) | 49.8 (`43.3 ms`) | *(Pi live: `45–48 ms`)* | PASS (`148.1 / 55.4`) |
| **LIVE DEFAULT: All-VRAM 128K `q4` KV (`G=4`, `8-bank qsa_select`, `SLACK=512`)** | **6,195** | **`10,537 / 64.5 MiB` (0 spill)** | **105.8–123.9** *(133.7 pk)* | **93.3–96.9** *(103.1 pk, `33.0 ms`)* | **60.0** *(`32.3 ms`, **-25.4%!**)* | **61.6** *(**72.6 pk**, `38.3 ms`)* | **PASS (`215.7 pp` [+45.6%] / `54.0 tg`)** |

Live agentic measurements across **all 5 coding harnesses** (`reasoning_effort: high`, pure sampled `temp=0.6` + DRY `0.8/3`, zero loops, `exit=0`, `finish=stop`):

| Harness (Live via `llama-swap :8080`) | Real Prompt + Tools | Decode Speed | Draft Accept | Expert Hit | Status |
|---|---:|---:|---:|---:|---|
| **Claude Code** (`/v1/messages`) | **20,412 tok** · 23 tools | **111.1 tok/s** | 86.7% | 98.5% | `finish=stop` · 0 loops |
| **opencode** (`agent qwen4`) | **15,200 tok** · 12 tools | **100.4 tok/s** | 81.5% | 97.7% | `finish=stop` · 0 loops |
| **omp** (`defaultThinkingLevel: high`) | **10,671 tok** · 11 tools | **90.3 tok/s** *(99.5 @ 3K)* | 72.7% | 98.4% | `finish=stop` · 0 loops |
| **Hermes** (`model qwen4`) | **24,198 tok** · 32 tools | **83.9 tok/s** *(1,213 out)* | 71.5% | 98.5% | `finish=stop` · 0 loops |
| **Pi** (`pi-qwen4.cmd`) | **14,908 tok** · 28 tools | **81.7 tok/s** *(cold turn 1)* | 78.5% | 91.1% | `finish=stop` · 0 loops |

Profile breakdown on unseen prompts & 114K NIAH ([`benchmarks/verify_128k.py`](benchmarks/verify_128k.py) · [`benchmarks/bench_fresh.py`](benchmarks/bench_fresh.py)):

| Profile (`RustingStrata` Vulkan + `topk_rows.spv`) | Live Harnesses (`high`, 11K–24K) | Sampled Code (`temp=0.6`) | Greedy Code (`temp=0`) | Unseen `prose_raft` | 113,907-tok NIAH | 14K / 114K Prefill | Cold Load |
|---|---:|---:|---:|---:|---|---:|---:|
| **`balanced`** *(default via `llama-swap`: `chunk 512`, `mtp 3`, `topk_rows.spv`, `HA_NO_STAGE=1`, `NO_COND=1`, `SLACK=512`, `THRESH=7,5`, DRY `0.8/3`, `--tail-skip 7`)* | **81.7–111.1 tok/s** *(all 5 pass)* | **99.2–107.5 tok/s** | **118.8 tok/s** *(124.7 @ mtp 4)* | **72.5–77.0 tok/s** | **PASS** (55.4 tok/s) | **383–402 / 148 tok/s** | **7 s** |
| **`fast-prefill`** (`chunk 1024`, `mtp 3`, KV staging ON, `topk_rows.spv`, DRY `0.8/3`, `--tail-skip 7`) | — | **77.9–90 tok/s** | **96.9–102.5 tok/s** | **77.0–77.3 tok/s** | **PASS** (51–55 tok/s) | **579 / 261.0 tok/s** | **7 s** |
| **`strict-lossless`** (`chunk 1024`, KV staging ON, full 8/8 routing) | — | — | **91.4–94.2 tok/s** | **66.1 tok/s** | **PASS** (51.1 tok/s) | **579 / 261.0 tok/s** | **7 s** |

Warm repeated code prompts peak at **124.7–131.1 tok/s**. All profiles pass thinking (`low`/`high`/`xhigh`/`off`), OpenAI tool calling (`/v1/chat/completions`), and Anthropic Messages (`/v1/messages`) with zero OOMs.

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
| 🧠 | **All-VRAM 128K `q4` KV (`STRATA_KV_HOST` unset) + Wave32 AMD `G=4` GQA + 8-banked `qsa_select.spv`** | **-25.4% step latency at 28K** (`43.3 → 32.3 ms/step`) · **55K `high` `61.6` (`72.6` pk)** · **+45.6% 114K prefill (`215.7 pp/s`)** | Even on sparse Qwen4, `STRATA_KV_HOST=all` becomes a PCIe bottleneck past ~20K because `blk.40` (dense MTP head) attends all 25K–128K tokens `3×/step` and 10 QSA layers do `4 × 2,048` scattered PCIe gathers/step. Narrowing AMD's Vega `gqa1` workaround to `wave64` + capping `G=4` (avoiding RDNA2 `G=8` VGPR spill) cuts VRAM `q4` attention **`4.2–5.1×`** (`blk.40` 50K: `2,260.6 → 474.6 µs`), and 8-banked `qsa_select.spv` runs **`2.9–6.3×`** faster. Keep `STRATA_KV_HOST=all` (or `0..40`) only for 8 GB cards or <16K-only runs! |
| 🏎️ | **Vulkan 1.3 GPU [`topk_rows.spv`](patches/topk_rows.spv)** + [`rustingstrata-rdna2-topk-and-headroom.patch`](patches/rustingstrata-rdna2-topk-and-headroom.patch) | **+29.2% sampled code** (`77.5 -> 100.1`) · **81.7–111.1 tok/s** live across all 5 harnesses | Upstream `RustingStrata` Vulkan lacked `topk_rows` (CUDA-only), forcing every sampled (`temp > 0`) step to copy **4–6 MB** of 248K f32 logits over PCIe and scan them on CPU. Our bit-exact 2-pass Vulkan `topk_rows.spv` extracts top-32 on GPU (reusing existing `XQ` scratch, 0 extra VRAM) and downloads **1 KB** instead of **4 MB**, saving `4.6–10.0 ms/step` with 100% exact Qwen4 sampling! |
| 📦 | **`--chunk 512` + `--mtp 3` + `STRATA_HA_NO_STAGE=1` + `STRATA_WDDM_SLACK_MB=512` + `STRATA_MTP_ADAPT_THRESH=7,5`** | **0 MiB WDDM spill** · **107.5 tok/s** sampled code · **75.4 tok/s** 12K `<think>` @ 52% acc | Cuts prefill scratch (`1,142 -> 214 MiB`), leaves `512 MiB` WDDM headroom so `dwm`/Parsec/Sunshine never silently evict ~300 MiB of weights over PCIe (`+16–29%` over `slack=32`!), and keeps MTP `k=3/2` alive through `<think>` (`>=7 -> 3, >=5 -> 2`). |
| 🎯 | **`STRATA_VK_NO_COOP=1` · `NO_TQ=1` · `NO_COND=1` · `PRIORITY=high` · `NO_PAGEOUT=1` · `MOE_PREFETCH=1`** | **+15–25%** on prose and depth | Skips slower cooperative-matrix, async transfer-queue sync, and 40×/step conditional-rendering stalls on Windows AMD Vulkan, stops OS working-set trimming, and prefetches next-layer MoE weights into RDNA2's **96 MB Infinity Cache**. |
| 🧭 | **`--reasoning-effort high --temp 0.6 --answer-temp 0.25 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3`** | **0 loops & crisp tool calls across all 5 harnesses** · **81.7–111.1 tok/s** @ 10K–24K | `presence=1.5` fires on every token and clashes with MTP drafts. Replacing it with `presence=0.0` + **DRY (`0.8 / 1.75 / 3`)** + `--answer-temp 0.25` keeps `<think>` creative at `0.6`, locks XML/JSON tool calls crisp at `0.25`, and keeps GPU `topk_rows` 100% exact and zero-overhead. |
| 🧩 | **Multi-token `moe_combine.spv` wave-sync fix + hardened XML tool parser** | **100% deterministic `--mtp 3 == --mtp 0` parity** · cold MTP accept **48% -> 68.4%** | Fixes an AMD Adrenalin Vulkan race in `moe_combine.comp` where Waves 1–7 read stale CPU mailbox BAR words on `nt > 1` steps when experts missed VRAM (which caused garbled/doubled tokens and malformed tool calls on cold runs), and hardens `src/chat.rs` XML streaming so malformed tags never leak a dangling `{`. |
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

Checks out verified `v1.8.4` commit `1430b05` (multi-token AVX2 CPU MoE + merged PR #404 `moe_combine` wave-sync fix + PR #372 Vulkan `STRATA_KV_HOST=all`), installs our precompiled SPIR-V shaders + [`patches/rustingstrata-rdna2-topk-and-headroom.patch`](patches/rustingstrata-rdna2-topk-and-headroom.patch) (standalone patch repo & deep dive: **[AfroPK/rustingstrata-rdna2-patch](https://github.com/AfroPK/rustingstrata-rdna2-patch)**), and compiles with `RUSTFLAGS="-C target-cpu=native"` (~4 min LTO release build; no `glslc` needed):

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
| Garbled/doubled tokens or malformed XML tool calls (`Raw JSON: {`) on cold `--mtp > 0` runs | Unpatched AMD Adrenalin Vulkan `moe_combine.comp` wave-sync race (Waves 1–7 reading stale CPU mailbox BAR words when experts miss VRAM) | Rebuild with the updated [`patches/rustingstrata-rdna2-topk-and-headroom.patch`](patches/rustingstrata-rdna2-topk-and-headroom.patch) + [`patches/moe_combine.spv`](patches/moe_combine.spv) (`.\scripts\build-rustingstrata.ps1`) and add `--answer-temp 0.25` |
| Agentic `high` thinking stuck at ~40–48 tok/s at 13K+ context | `--presence-penalty 1.5` clashes with MTP drafts + clones 1 MB logits per verify row, and `--mtp 5` triggers extra CPU misses | Pass **`--chunk 512 --mtp 3 --reasoning-effort high --temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3`** (keeps default `STRATA_MTP_ADAPT=1`) -> jumps to **64.4 tok/s** @ 14K stress and **72–93 tok/s** live across all 5 harnesses (0 loops) |
| Model enters a 32K-token thinking loop on a long agent prompt | `--think-temp 0` bypasses all penalties in `verify_greedy` (`src/gpu_model.rs:4236`) | Remove `--think-temp 0`; use sampled `--temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3` |
| Decode stuck at ~55–60 tok/s | Default `--chunk 4096` eating 1,142 MiB VRAM, or `STRATA_VK_DP4=0` unset | Pass `--chunk 512` (or `1024`) and verify `STRATA_VK_DP4=0` is in the server's environment |
| `allocate 98304` or `2097152 bytes: A device memory allocation has failed` on request 1 | Unpatched `RustingStrata` filling VRAM to 0 MiB free on WDDM | Apply [`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch) and rebuild |
| `out of memory: ... would cut into the N MiB --vram-margin` | Passing `--vram-margin` turns on strict `VK_EXT_memory_budget` floor checks against `dwm.exe` | Omit `--vram-margin` and rely on the headroom patch instead |
| `omp` returns 404 or fails against `llama-swap` | `~/.omp/agent/models.yml` still uses `api: openai-responses` | Switch `api:` to `openai-completions` and restart `omp` |
| 114K prefill takes ~13 min instead of ~7 min | `STRATA_HA_NO_STAGE=1` + `--chunk 512` (`max-decode`) | Switch back to `-Profile balanced` (`--chunk 1024`, KV staging ON) |
| Minor typos on long NIAH (e.g. `LS7-trees`) | `--kv q2` quantization loss | Use `--kv q4` |

<p><img src=".github/assets/section-notes.png" alt="06 Notes" width="100%"></p>

- **Standalone patch repo (for any RDNA2 model on `RustingStrata`):** **[AfroPK/rustingstrata-rdna2-patch](https://github.com/AfroPK/rustingstrata-rdna2-patch)** — standalone Vulkan 1.3 `topk_rows.comp`/`.spv` shader, unified patch, Windows/Linux build scripts, GPU bit-exactness test, and technical deep dive.
- **16 GB RDNA2 (RX 6800 / 6800 XT / 6900 XT / 6950 XT):** Use the same config — `RustingStrata` automatically scales up to ~9,800–10,496 / 10,496 GPU experts, clearing 100–120+ tok/s even with `-Profile strict-lossless`.
- **8 GB RDNA2 (RX 6600 / 6600 XT / 6650 XT):** Use `--chunk 512` with `STRATA_KV_HOST=all` and a smaller quant (`ISTA IQ2_S` 12.47 GiB or `Unsloth UD-IQ2_XXS` 11.06 GiB) so more experts stay in VRAM.
- **Desktop VRAM:** Virtual display adapters (e.g. Parsec) and heavy browser tabs shrink free VRAM on Windows. Rebooting to a clean desktop (~350 MiB `dwm.exe`) automatically adds ~750 GPU experts without changing any flags.
- **Linux (Mesa RADV):** All `STRATA_*` env vars apply on Linux Vulkan too; the WDDM headroom patch is usually unnecessary on RADV.
- **Repo layout:** [`patches/`](patches/) · [`scripts/`](scripts/) · [`benchmarks/`](benchmarks/) · [`configs/`](configs/) · [`docs/ENGINE-RESEARCH.md`](docs/ENGINE-RESEARCH.md).
- **Credits & license:** [RustingStrata](https://github.com/RustingStudio/RustingStrata) · [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [llama-swap](https://github.com/mostlygeek/llama-swap) · [PolyStrata](https://github.com/simplexai-labs/PolyStrata) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · Guide, patches, and scripts released under the [MIT License](LICENSE).

<p align="center">
  <img src=".github/assets/footer.png" alt="play games · make games" width="100%">
</p>
