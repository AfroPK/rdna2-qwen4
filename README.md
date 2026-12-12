# `rdna2-qwen4-100tps`

<p align="center">
  <img src="https://img.shields.io/badge/AMD%20RDNA2%20%C2%B7%20gfx1031-D6246E?style=for-the-badge&labelColor=0B0608" alt="AMD RDNA2 gfx1031">
  <img src="https://img.shields.io/badge/Qwen4--35B--A3B%20%C2%B7%20128K-0B0608?style=for-the-badge&labelColor=0B0608" alt="Qwen4-35B-A3B 128K">
  <img src="https://img.shields.io/badge/Decode%20%C2%B7%2097--106%20tok%2Fs-D6246E?style=for-the-badge&labelColor=0B0608" alt="Decode 97-106 tok/s">
  <img src="https://img.shields.io/badge/114K%20NIAH%20%C2%B7%20PASS-0B0608?style=for-the-badge&labelColor=0B0608" alt="114K NIAH PASS">
</p>

Complete research log, tuning guide, patch, scripts, benchmarks, and harness configs to run **Qwen4-35B-A3B** (`ISTA GSQ-RCO IQ3_XXS`, 14.47 GiB + 10.73 GiB PLE) at **100+ tok/s decode** with a verified **128K (`131,072`) context window** on a **12 GB AMD RDNA2 GPU (RX 6750 XT)** — **~2× faster** than mainline `llama.cpp` ROCm (`b13171`) and `PolyStrata` HIP.

> [!NOTE]
> **Verified test rig (2026-12-11):** Windows 11 Pro (`26200`) · AMD Radeon **RX 6750 XT 12 GB** (`gfx1031`, 432 GB/s, PCIe Gen4 x16, Adrenalin `26.11.2`, driver `32.0.21045.29003`) · AMD **Ryzen 7 5700X** (8C/16T Zen 3, AVX2/FMA/BMI2) · **32 GB DDR4-3200** · `rustc 1.100.1` · `RustingStrata` `ca1ec6f` + [`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch). All numbers below were measured **with Windows `dwm.exe` active** (~1.2 GiB non-reclaimable VRAM / 2 virtual displays); a clean desktop after reboot fits ~700–900 more experts in VRAM.

---

## Measured Speed at 128K Context (`--ctx 131072`)

All tests use zero-repetition **unseen** prompts after an unrelated warmup ([`benchmarks/verify_128k.py`](benchmarks/verify_128k.py) and [`benchmarks/bench_fresh.py`](benchmarks/bench_fresh.py)) — never repeating the same prompt to inflate n-gram hits.

### Production Profiles (`RustingStrata` Vulkan, RX 6750 XT 12 GB)

| Profile | Unseen `code_lru` | Unseen `code_json` | Warm `code_warm` | Unseen `prose_raft` | **113,907-tok NIAH** | 114K Prefill | Cold Load |
|---|---:|---:|---:|---:|---|---:|---:|
| **`balanced`** (default via `llama-swap`: `chunk 1024`, KV staging ON, `--tail-skip 7`) | **96.9–100.2 tok/s** | **93.8–102.5 tok/s** | **98.3–101.3 tok/s** | **77.0–77.3 tok/s** | **PASS** (**~51–55 tok/s**) | **261.0 tok/s** | **7 s** |
| **`max-decode`** (`chunk 512`, `STRATA_HA_NO_STAGE=1`, `--tail-skip 7`) | **95.6 tok/s** | **105.9 tok/s** | **97.5 tok/s** | **72.5–75.7 tok/s** | **PASS** (**55.4 tok/s**) | 148.1 tok/s | **7 s** |
| **`strict-lossless`** (`chunk 1024`, KV staging ON, full 8/8 routing) | **94.2 tok/s** | **91.4 tok/s** | **89.4 tok/s** | **66.1 tok/s** | **PASS** (**51.1 tok/s**) | **261.0 tok/s** | **7 s** |

*Warm repeated code prompts peak at **110.3–131.1 tok/s**; all three profiles pass thinking mode (`reasoning_effort: low/high/xhigh/off`), OpenAI tool calling (`/v1/chat/completions`), and Anthropic Messages (`/v1/messages`) at **77–95 tok/s** with **0 OOM errors**.*

---

## Engine Showdown (Apples-to-Apples at 128K on RX 6750 XT)

Every viable December 2026 inference engine for Qwen4-35B-A3B (`qwen4exp`) was installed, built if needed, and benchmarked on the exact same model and hardware. See [`docs/ENGINE-RESEARCH.md`](docs/ENGINE-RESEARCH.md) for the full audit (including engines ruled out for RDNA2).

| Engine (Dec 2026) | Backend | Unseen Code (`lru` / `json`) | Unseen Prose | 8.8K–114K NIAH | Why it won or lost on RDNA2 12 GB |
|---|---|---:|---:|---|---|
| **`RustingStrata main` (`ca1ec6f`, tuned)** | **Windows Vulkan** | **96.9 / 102.5 tok/s** | **77.0 tok/s** | **PASS @ 114K** (51–55 tok/s) | **Winner.** `STRATA_VK_DP4=0` float GEMM + `STRATA_KV_HOST=all` frees 720 MiB VRAM for ~7,000–7,365 GPU experts (96–98% hit rate) + MTP-5 + suffix/ngram cascade. |
| `PolyStrata v0.2.20-poly.13` | Windows HIP (`hip-rdna2`, ROCm 10.2) | 53.8 / 53.8 tok/s | 41.5 tok/s | **PASS @ 8.8K** (784 pp / 41.3 tg) | Excellent BasinKV (122–134 MiB GPU KV at 128K) and fast prefill, but HIP RDNA2 decode is ~1.9× slower than tuned Vulkan. |
| `RustingStrata main` (`ca1ec6f`) | Windows HIP (ROCm 10.2) | 50.2 tok/s | 43.0 tok/s | — | Windows WDDM HIP cannot map `STRATA_KV_HOST=all` at identical UVA pointers, and HIP decode trails Vulkan `DP4=0` by ~80%. |
| `llama.cpp b13171` | Windows ROCm 10.0 + TheRock 10.2 DLLs | 47.7–49.5 / 46.0–48.4 tok/s | 34.0–36.2 tok/s | **PASS @ 8.8K** (781 pp / 32.6 tg) | Rock-solid fallback (`ncmoe 28–30`), ~2× slower decode than tuned `RustingStrata` Vulkan and drops to ~29–33 tok/s at deep context. |
| `ik_llama.cpp main` (`528fc2a`) | WSL2 ROCm `gfx1031` (`librocdxg`) | 16.4 tok/s | 12.6 tok/s | — | Compiles for `gfx1031` with [`patches/ik_llama-rocm-gfx1031.patch`](patches/ik_llama-rocm-gfx1031.patch), but WSL2 `AqlEmulationPm4` + `/mnt/c` 9p PLE I/O bottlenecks decode. |
| DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) | Both PolyStrata HIP & RustingStrata Vulkan | 43.3–46.4 tok/s | 33.5–42.5 tok/s | — | **Slower than MTP on 12 GB VRAM:** the 400–659 MiB draft model evicts ~400–650 GPU experts and lower acceptance (28–46%) multiplies CPU expert misses. |

---

## The 7 Breakthroughs That Unlocked 100+ tok/s on RDNA2

Every single setting below was validated by controlled A/B testing (raw progression ledger in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)):

| # | Knob / Change | Measured Impact on RX 6750 XT | Why It Works on RDNA2 (`gfx1031`) |
|---|---|---|---|
| 1 | **`STRATA_VK_DP4=0`** | **+28% decode** (warm code `86.4 -> 110.3 tok/s`, unseen prose `56 -> 65.5 tok/s`) | AMD's Windows Vulkan driver advertises `VK_KHR_shader_integer_dot_product`, so `RustingStrata` defaults to int8 DP4a GEMM. On RDNA2 (`gfx1031`), FP16/float GEMM is dramatically faster than int8 DP4a. |
| 2 | **`STRATA_KV_HOST=all`** | **+650 GPU experts** (`96–98%` hit rate) & **flat decode from 6K to 48K** (`46.6 -> 46.7 tok/s`) | Added Dec 11 in `RustingStrata` PR #372. Moves Qwen4's 720 MiB 128K `q4` KV cache to host-visible GTT RAM. Because Qwen4 only has 10 sparse QSA attention layers (2 KV heads, top-512), GPU reads over PCIe 4.0 x16 cost almost nothing while freeing 720 MiB VRAM for experts. |
| 3 | **`--chunk 1024`** (instead of default `4096`) | **+727 GPU experts** (`6,458 -> 7,185`, decode `59.3 -> 80.8+ tok/s`) while keeping **261 tok/s** 114K prefill | Default `--chunk 4096` reserves **1,142 MiB** of static prefill scratch in VRAM. `--chunk 1024` shrinks that to **346 MiB** (+796 MiB for experts) without starving long-context prefill. (`--chunk 512` + `STRATA_HA_NO_STAGE=1` pushes unseen code to **105.9 tok/s**, at the cost of 114K prefill dropping from 261 to 148 tok/s.) |
| 4 | **`STRATA_VK_NO_COOP=1` + `STRATA_VK_NO_TQ=1` + `STRATA_VK_PRIORITY=high` + `STRATA_NO_PAGEOUT=1` + `STRATA_MOE_PREFETCH=1`** | **+15–25% decode** on prose & 6K depth | Disables slower cooperative-matrix and async transfer-queue sync paths on Windows AMD Vulkan, prevents OS working-set trimming, and enables next-layer MoE prefetching into the RX 6750 XT's **96 MB Infinity Cache (L3)**. |
| 5 | **`--mtp 5 --spec-type suffix,ngram-simple`** | **+10–13% lossless** over `suffix` alone; **~2× faster** than DFlash2 | Combines Qwen4's embedded MTP head (`blk.40`, zero extra draft-model VRAM) with suffix-tree + n-gram cascade (`61–75%` draft acceptance). |
| 6 | **`--fast-cpu` + `--tail-skip 7`** | `--fast-cpu`: **+8–23%** on code (`76.7 -> 94.3 tok/s`); `--tail-skip 7`: **+6–11%** (`91.4 -> 102.5 tok/s`, prose `66.1 -> 77.0 tok/s`) | `--fast-cpu` uses Q8_K AVX2 SIMD on the Zen 3 CPU for the 2–4% of routed experts that miss VRAM. `--tail-skip 7` skips only the lowest-weight 8th expert *if* it misses VRAM (<0.4% routed weight; passed 114K NIAH, tools, and thinking). Omit `--tail-skip 7` (`-Profile strict-lossless`) if you want strict 8/8 routing at 91–94 tok/s. |
| 7 | **[`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch)** | **0 / N OOMs** across cold starts & 114K prompts | Passing `--vram-margin` on Windows WDDM fails when `VK_EXT_memory_budget` counts `dwm.exe`'s reclaimable VRAM, while omitting it skipped subtracting `lazy_scratch`, leaving 0 MiB for the first 96 KB–2 MiB runtime allocation. Always reserving `lazy_scratch + 128 MiB` fixes cold OOMs permanently while auto-scaling GPU experts to free VRAM. |

> [!WARNING]
> **Avoid `--kv q2` and `--kv turbo*` on Vulkan:**
> - `--kv q2` introduced minor token corruption on 8.8K NIAH (`"LS7-trees"` instead of `"LSM-trees"`). Stick to **`--kv q4`** (passed 113,907-token NIAH cleanly with zero degradation).
> - `--kv turbo3` is intentionally disabled on Vulkan upstream (`src/vulkan/mod.rs:401` — wrong text & 64 KB shared-memory requirement).
> - Avoid `--prefill-cpu` (slowed 6K prefill from 602 to 506 tok/s on Zen 3 + RX 6750 XT).

---

## Step-by-Step Reproduction Guide (Windows 11 + RDNA2)

### Prerequisites
- **GPU:** AMD RDNA2 discrete GPU — **12 GB** (RX 6700 XT / 6750 XT) or **16 GB** (RX 6800 / 6800 XT / 6900 XT / 6950 XT). *(See [Adapting for 8 GB / 16 GB RDNA2](#adapting-for-8-gb--16-gb-rdna2-cards) below.)*
- **Driver:** Current AMD Adrenalin driver with Vulkan 1.3 (tested with `26.11.2`).
- **RAM:** **32 GB system RAM** recommended (`14.47 GiB` shard 1 + `10.73 GiB` PLE + `720 MiB` host KV).
- **Tools:** Git, Rust toolchain (`rustup` + MSVC C++ Build Tools), Python 3.10+, and Hugging Face CLI (`pip install -U huggingface-hub`).

---

### Step 1 — Download the Split Model (Shard 1 + PLE Shard 2)

`Qwen4-35B-A3B` stores its `10.73 GiB` per-layer token embedding (PLE) n-gram table in shard 2. We pair **ISTA-DASLab's GSQ-RCO `IQ3_XXS`** (3.25 bpw, `14.47 GiB`, 100.2% of BF16 task average per ISTA) with **Unsloth's `IQ4_NL` PLE shard 2** (`10.73 GiB`) and hardlink them together:

```powershell
.\scripts\download-model.ps1 -ModelsDir C:\models
```

> [!TIP]
> Always download the two shards **sequentially** (the script does this automatically). Running two `hf download` commands in parallel triggers `hf_xet` cache-lock retries.

**Verification gate:** Confirm both files exist and the hardlink points to shard 2:
```powershell
Get-Item C:\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF\*.gguf | Select-Object Name, Length
```
You should see `...-00001-of-00002.gguf` (~15.5 GB) and `...-00002-of-00002.gguf` (~11.5 GB).

---

### Step 2 — Build Patched `RustingStrata` Natively for Your CPU

This checks out verified commit `ca1ec6f` (which includes PR #372 Vulkan `STRATA_KV_HOST=all`), applies [`patches/rustingstrata-wddm-vram-headroom.patch`](patches/rustingstrata-wddm-vram-headroom.patch), and compiles with `RUSTFLAGS="-C target-cpu=native"` so CPU-resident MoE misses use your CPU's fastest SIMD (AVX2/FMA/BMI2 on Zen 3, AVX-512 on Zen 4/5):

```powershell
.\scripts\build-rustingstrata.ps1 -InstallDir C:\Tools\rustingstrata-main
```

*(Pass `-Latest` if you want to test newer `origin/main` commits; note the patch may already be upstreamed in future commits.)*

**Verification gate:**
```powershell
C:\Tools\rustingstrata-main\target\release\rustingstrata.exe --version
```
Build takes ~4 minutes (LTO release build).

---

### Step 3 — Start the 128K Server

Run the standalone launcher (defaults to `-Profile balanced` on `http://127.0.0.1:8080`, `--ctx 131072`):

```powershell
.\scripts\serve-qwen4-128k.ps1
```

Or pick another verified profile:
```powershell
.\scripts\serve-qwen4-128k.ps1 -Profile strict-lossless   # 100% full 8/8 expert routing (~91-94 tok/s)
.\scripts\serve-qwen4-128k.ps1 -Profile max-decode        # chunk 512 + NO_STAGE (~96-106 tok/s, slower 114K pp)
```

**Verification gate:** Within **~7–10 seconds**, startup logs should show:
```text
GPU memory: ~2797 MB for weights and state (KV 720 MB for 131072 tokens, prefill 346 MB); plus ~7000+ of 10496 experts on the GPU
settings: ctx 131072, kv q4, chunk 1024 (flag), mtp 5 (flag), ...
```
And `curl http://127.0.0.1:8080/health` returns HTTP `200`.

---

### Step 4 — Verify Speed, 114K Needle Retrieval, Thinking, Tools, and Anthropic API

With the server running on `:8080`:

```powershell
# Quick unseen + warm speed check (~30 seconds)
python .\benchmarks\verify_128k.py --url http://127.0.0.1:8080

# Full verification: unseen + warm + 113,907-token NIAH + thinking + OpenAI tools + Anthropic /v1/messages (~8 min)
python .\benchmarks\verify_128k.py --url http://127.0.0.1:8080 --full
```

Expected pass criteria on a 12 GB RX 6750 XT (`balanced` profile):
- `[code_lru]` & `[code_json]`: **~93–103 tok/s**
- `[prose_raft]`: **~75–78 tok/s**
- `[niah_118k]`: **`PASS=True`**, `pp=113907` (~250–265 tok/s), `decode` **~51–55 tok/s**
- `[think_low]`, `[tool_call]`, `[anthropic_messages]`: all **`OK=True` / `has_reasoning=True`**

---

## Wiring into `llama-swap` and Coding Harnesses

Ready-to-use sanitized configs live in [`configs/`](configs/):

| Target | Config Template | Key Compatibility Notes |
|---|---|---|
| **`llama-swap`** | [`configs/llama-swap.yaml`](configs/llama-swap.yaml) | Uses native `env:` list + `checkEndpoint: /health` for `128K` default (`qwen4-35b-iq3xxs-local`), `64K`, and `256K` entries. |
| **Pi** | [`configs/harnesses/pi-models.json`](configs/harnesses/pi-models.json) | Set `"contextWindow": 131072` and **`"thinkingTokenBudgetField": "thinking_budget"`** (not `llama.cpp`'s `thinking_budget_tokens`!). |
| **opencode** | [`configs/harnesses/opencode.jsonc`](configs/harnesses/opencode.jsonc) | Set `"limit": { "context": 131072, "output": 32768 }` under `provider.llamaswap.models`. |
| **Hermes** | [`configs/harnesses/hermes-config.yaml`](configs/harnesses/hermes-config.yaml) | Set `context_length: 131072` under `providers.llamaswap.models`. |
| **omp** (`oh-my-pi`) | [`configs/harnesses/omp-models.yml`](configs/harnesses/omp-models.yml) | **Critical:** switch `api: openai-responses` -> **`api: openai-completions`**. `RustingStrata` implements `/v1/chat/completions` and `/v1/messages`, not `/v1/responses`. |
| **Claude Code** | [`configs/harnesses/claude-qwen4.cmd`](configs/harnesses/claude-qwen4.cmd) | Points `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` directly at `RustingStrata`'s native `/v1/messages` translator with `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`. |

---

## Adapting for 8 GB / 16 GB RDNA2 Cards & Linux

- **16 GB RDNA2 (RX 6800 / 6800 XT / 6900 XT / 6950 XT):** Use the exact same settings — `RustingStrata` automatically scales up to **~9,800–10,496 / 10,496 experts** (94–100% resident in VRAM!), pushing decode well past **100–120+ tok/s** even with `-Profile strict-lossless` (no `--tail-skip` needed!). You can also test `UD-IQ4_XS` (`19.5 GiB` shard 1) on 16 GB.
- **12 GB RDNA2 (RX 6700 XT / 6750 XT):** Close GPU-heavy apps / virtual display adapters if you want even more headroom. Our benchmarks ran with `dwm.exe` holding ~1.2 GiB VRAM (`~6,980–7,365` experts in VRAM); a clean desktop (~350 MiB `dwm.exe`) frees ~850 MiB for **~750 more resident experts**.
- **8 GB RDNA2 (RX 6600 / 6600 XT / 6650 XT):** Drop `--chunk` to `512`, keep `STRATA_KV_HOST=all`, and consider a smaller quant (`ISTA IQ2_S` `12.47 GiB` or `Unsloth UD-IQ2_XXS` `11.06 GiB`) so a higher fraction of experts stay VRAM-resident.
- **Linux (Mesa RADV):** All the same `STRATA_*` env vars apply on Linux Vulkan (`RADV`). You generally do **not** need the WDDM headroom patch on Linux, and RADV often leaves even more VRAM free than Windows WDDM.

---

## Repository Layout

```text
rdna2-qwen4-100tps/
├── README.md                                  # This guide
├── LICENSE                                    # MIT
├── patches/
│   ├── rustingstrata-wddm-vram-headroom.patch # 1-line WDDM Vulkan scratch headroom fix (ca1ec6f)
│   └── ik_llama-rocm-gfx1031.patch            # Bonus HIP gfx1031 compile patch for ik_llama.cpp (528fc2a)
├── scripts/
│   ├── download-model.ps1                     # Sequential HF download + PLE hardlink
│   ├── build-rustingstrata.ps1                # Clone, patch, and native Zen/x64 build
│   ├── serve-qwen4-128k.ps1                   # Parameterized standalone server launcher (3 profiles)
│   └── serve-qwen4-128k.cmd                   # cmd.exe wrapper
├── benchmarks/
│   ├── bench_fresh.py                         # Zero-repetition unseen prompt + multi-depth NIAH bench
│   ├── verify_128k.py                         # Full 114K NIAH + thinking + tools + Anthropic /v1/messages suite
│   └── RESULTS.md                             # Complete raw A/B tuning log & failure/fix ledger
├── configs/
│   ├── llama-swap.yaml                        # Ready-to-use llama-swap config (128K / 64K / 256K)
│   └── harnesses/                             # Sanitized templates for Pi, opencode, Hermes, omp, Claude Code
└── docs/
    └── ENGINE-RESEARCH.md                     # Dec 2026 RDNA2 engine landscape audit
```
