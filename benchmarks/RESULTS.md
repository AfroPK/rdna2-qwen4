# Complete Tuning Progression & Benchmark Ledger

All measurements were taken on **2026-12-11** on the same machine:
- **GPU:** AMD Radeon RX 6750 XT (`gfx1031`, 12,272 MiB VRAM, 432 GB/s, PCIe Gen4 x16, Adrenalin `26.11.2`)
- **CPU / RAM:** AMD Ryzen 7 5700X (8C/16T Zen 3, AVX2/FMA/BMI2) / 32 GB DDR4-3200
- **Model:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS` (`14.47 GiB`) + `unsloth` `UD-IQ4_XS` PLE shard 2 (`10.73 GiB`)
- **Context:** `--ctx 131072` (128K) across every row below unless explicitly noted.

---

## Phase 1 — Cross-Engine Baselines at 128K

| Run | Engine / Backend | Key Flags | Unseen `code_lru` | Unseen `code_json` | Unseen `prose_raft` | NIAH (Depth / Result / pp / tg) |
|---|---|---|---:|---:|---:|---|
| 1.1 | `llama.cpp b13019` ROCm *(prior baseline)* | `ncmoe 30`, `q4_0`, `mtp 3` | 39–45 | 39–45 | — | 119K PASS (444 pp / 29 tg) |
| 1.2 | `ik_llama.cpp 528fc2a` WSL2 ROCm | `-cmoe --moe-cache-mib 6500 classlru -dple -rtr` | 8.7 | — | — | — |
| 1.3 | `ik_llama.cpp 528fc2a` WSL2 ROCm | `-ncmoe 28 --moe-cache-mib 1000 classlru -dple -rtr suffix+mtp3` | 16.4 | — | 12.6 | — |
| 1.4 | `llama.cpp b13171` ROCm + TheRock 10.2 | `ncmoe 30`, `moe-cache 1000`, `q4_0`, `mtp 3` | 47.7 | 46.0 | 34.0 | 8.8K **PASS** (780.6 pp / 32.6 tg) |
| 1.5 | `llama.cpp b13171` ROCm + TheRock 10.2 | `ncmoe 28`, `moe-cache 1000`, `q4_0`, `mtp 3 + ngram-simple` | 49.5 | 48.4 | 36.2 | — |
| 1.6 | `RustingStrata main` HIP (ROCm 7.2) | `m2400`, `q4`, `mtp 3` (dot2 fallback) | 45.3 | — | 39.9 | — |
| 1.7 | `RustingStrata main` HIP (ROCm 10.2) | `m512`, `q2`, `mtp 4`, `suffix` (`hipblasGemmEx`) | 50.2 *(57.5 peak)* | — | 43.0 | — |
| 1.8 | `PolyStrata v0.2.20-poly.13` HIP-RDNA2 | DFlash2 (`model.safetensors`, `2.34 ms/rd`) + BasinKV | 43.3 | — | 42.5 | — |
| 1.9 | `PolyStrata v0.2.20-poly.13` HIP-RDNA2 | MTP + `--cold-lut` + `--defer-rank 4` + BasinKV (122 MiB KV) | 53.8 | 53.8 | 41.5 | 6K **PASS** (784.3 pp / 41.3 tg) |

---

## Phase 2 — Discovering the RDNA2 Vulkan Path (`RustingStrata main` `ca1ec6f`)

| Run | Key Changes | GPU Experts | Unseen `code_lru` | Unseen `code_json` | Unseen `prose_raft` | Warm Code / NIAH Notes |
|---|---|---|---:|---:|---:|---|
| 2.1 | Vulkan + `NO_COOP=1` + `KV_HOST=all` (default `DP4=1`), `q4`, `mtp 4`, `suffix` | ~7,185 | 74.2 *(pass1)* | — | 56.1 | 86.4 warm code |
| 2.2 | Same as 2.1 with `mtp 5` (`DP4=1`) | ~7,185 | — | — | 54.6 | 92.9 warm code (101.7 peak) |
| 2.3 | **`STRATA_VK_DP4=0`** (`q4`, `mtp 4`, `suffix`, NO `NO_TQ`) | ~7,185 | **92.3** | 69.8 | 52.7 | **110.3 warm code**; 6K NIAH PASS (601.6 pp / 46.6 tg); **47.8K NIAH PASS** (430.7 pp / **46.7 tg** — zero decode drop!) |
| 2.4 | Pure MTP (`q4`, `mtp 4`, NO `suffix`, `DP4=0`) | ~7,185 | 85.5 | 71.9 | 46.5 | Confirms `suffix` adds +7–13% over MTP alone |
| 2.5 | DFlash2 (`STRATA_DFLASH_BLOCK=4`, `DP4=0`) | ~6,500 | 46.4 | — | 33.5 | 28–40% acceptance; ruled out DFlash2 on 12 GB |
| 2.6 | **`+ NO_TQ=1 + PRIORITY=high + NO_PAGEOUT=1`** (`q4`, `mtp 3`, `suffix`, `t10`) | ~7,185 | 81.5 *(90.3 steady)* | 79.7 | 61.5 | Large prose & 6K jump (`46.6 -> 58.4` @ 6K) |
| 2.7 | Same as 2.6 with `--kv q2 --mtp 3 --threads 8` (100% lossless routing) | ~7,185 | **93.9** | 79.2 | **65.5** | Later NIAH caught minor `q2` typo (`LS7-trees`) -> returned to `q4` |
| 2.8 | Same as 2.6 with `--kv q4 --mtp 4 --tail-skip 7 --threads 8` | ~7,185 | **93.9** | **92.9** | **65.0** *(69.2 steady)* | Huge jump on `code_json` |

---

## Phase 3 — Unlocking Extra GPU Experts, `suffix,ngram-simple`, `--fast-cpu`, and `--mtp 5`

Base env for all Phase 3 runs: `STRATA_VK_NO_COOP=1`, `STRATA_KV_HOST=all`, `STRATA_VK_DP4=0`, `STRATA_VK_NO_TQ=1`, `STRATA_VK_PRIORITY=high`, `STRATA_NO_PAGEOUT=1`.

| Run | Config Delta | GPU Experts | Hit % | `code_lru` | `code_json` | `prose_raft` | 8.8K NIAH (pp / tg) | Key Lesson |
|---|---|---:|---:|---:|---:|---:|---|---|
| 3.1 | Default `--chunk 4096`, `q4`, `mtp 4`, `suffix` | 6,458 | 90–96% | 59.5 | 53.3 | 50.2 | — | Default `chunk 4096` eats **1,142 MiB** VRAM! Also hit cold 96 KB OOM. |
| 3.2 | Same + `MOE_PREFETCH=1` + `--fast-cpu` | 6,455 | 94–96% | 71.5 | 70.7 | 47.9 | — | `+20–33%` on code at identical expert count! |
| 3.3 | `--chunk dynamic` + `MOE_PREFETCH=1` + `--fast-cpu`, `suffix` | 6,155 | 93–96% | 75.5 | 74.9 | 59.0 | 743 pp / — | `--chunk dynamic` holds 1,984 MiB outside arena for up-to-16K chunks -> fewer experts. |
| 3.4 | Same as 3.3 + **`--spec-type suffix,ngram-simple`** | 6,155 | 93–96% | **85.0** | **82.3** | **64.0** | — | **`suffix,ngram-simple` gave +10–13% pure lossless speedup across all prompts!** |
| 3.5 | `--chunk 1024`, `q4`, `mtp 4`, `suffix,ngram-simple` (no prefetch/fcpu) | 7,185 | 93–97% | 80.8 | 83.1 | 60.7 | **PASS** (609.9 pp / 56.6 tg) | `chunk 1024` cuts prefill buffer `1,142 -> 346 MiB` (+727 experts). |
| 3.6 | `--chunk 512`, `q4`, `mtp 4`, `suffix,ngram-simple` | 7,308 | 96–98% | 88.8 | 75.7 | 67.2 | 430.1 pp / 58.6 tg | `chunk 512` cuts prefill buffer to `214 MiB` (+123 more experts). |
| 3.7 | `chunk 512` + `HA_NO_STAGE=1` + `MOE_PREFETCH=1` | **7,365** | 96–97% | 89.5 | 76.7 | 69.1 | **PASS** (411.3 pp / 57.8 tg) | `HA_NO_STAGE=1` frees 144 MiB staging (+57 experts). |
| 3.8 | Same as 3.7 + **`--mtp 5`** | 7,316 | 97–98% | **94.6** | 80.7 | **75.6** | — | `--mtp 5` boosted prose to **75.6 tok/s**! |
| 3.9 | Same as 3.7 (`--mtp 4`) + **`--fast-cpu`** | **7,365** | 96–98% | **96.4** | **94.3** | **71.8** | **PASS** (411.0 pp / **65.8 tg**) | `--fast-cpu` boosted `code_json` +23% and 8.8K NIAH decode to 65.8 tok/s with clean `q4` text. |
| 3.10 | `chunk 512` + `HA_NO_STAGE=1` + `MOE_PREFETCH=1` + `--mtp 5` + `--fast-cpu` (`t8`) | 7,316 | 93–98% | 76.0* | **97.5** | 69.0 | **PASS** (411.6 pp / 60.4 tg) | *Hit cold 2 MiB OOM on warmup -> led directly to the `lazy_scratch + 128 MiB` patch! |
| 3.11 | Same as 3.10 with `--mtp 6` | 7,308 | 96–98% | 86.6 | 80.7 | 71.4 | — | `--mtp 6` lowers acceptance (52–62%) and slows vs `--mtp 5`. |
| 3.12 | Same as 3.10 with `--threads 12` | 7,316 | 93–98% | 88.8 | 93.6 | 69.6 | — | Warmup Fibonacci hit **131.1 tok/s**; overall `--threads 8` (1 per Zen 3 physical core) matched or beat 12. |
| 3.13 | `chunk 256` + `mtp 5` + `--fast-cpu` | ~7,420 | 97–98% | 89.8 | 95.9 | 71.6 | **PASS** (271.0 pp / 65.2 tg) | Prefill drops too far (271 pp @ 8.8K) for marginal decode gain. |
| 3.14 | `chunk 1024` + `HA_NO_STAGE=1` + `mtp 5` + `--fast-cpu` (full 8/8) | 7,193 | 96–98% | **94.1** | **94.8** | **74.2** | **PASS** (**570.6 pp** / 62.3 tg) | Great balance of fast prefill + 94–95 tok/s full-routing decode. |
| 3.15 | `chunk 512` + `HA_NO_STAGE=1` + `mtp 5` + `--fast-cpu` + `--tail-skip 7` | 7,316 | 96–98% | 93.8 | **100.1** | **75.7** | **PASS** (411.2 pp / 64.4 tg) | First unseen 100+ tok/s break! |

---

## Phase 4 — Final Verification with WDDM Headroom Patch + True **113,907-Token** NIAH

After applying [`patches/rustingstrata-wddm-vram-headroom.patch`](../patches/rustingstrata-wddm-vram-headroom.patch) (`lazy_scratch + 128 MiB`) and rebuilding with `-C target-cpu=native`:

| Finalist | OOMs | GPU Experts | Unseen `code_lru` | Unseen `code_json` | Warm `code_warm` | Unseen `prose_raft` | **113,907-tok NIAH** | Thinking / Tools / Anthropic |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **A (`strict-lossless`)**: `chunk 1024`, KV staging ON, full 8/8 | **0 / 9** | 6,980 | **94.2** | **91.4** | **89.4** | **66.1** | **PASS** (**261.0 pp / 51.1 tg**) | **ALL PASS** (77.0 / 85.9 / 86.7 tok/s) |
| **B (`max-decode`)**: `chunk 512`, `HA_NO_STAGE=1`, `--tail-skip 7` | **0 / 9** | 7,175 | **95.6** | **105.9** | **97.5** | **72.5** | **PASS** (148.1 pp / **55.4 tg**) | **ALL PASS** (82.4 / 63.3 / 94.5 tok/s) |
| **C (`balanced` — direct)** `chunk 1024`, KV staging ON, `--tail-skip 7`, Qwen4 sampling | **0 / 6** | 6,980 | **100.2** | **93.8** | **98.3** | **77.3** | *(same prefill path as A: 261 pp)* | `temp=0.6` sampled code: **77.1 tok/s** |
| **C (`balanced` — live via `llama-swap` `:8080`)** | **0 / 8** | 6,980 | **96.9** | **102.5** | **101.3** | **77.0** | — | Anthropic `/v1/messages`, OpenAI tools, `omp` headless, & `64K` swap: **ALL PASS** |

---

## Phase 5 — Realistic 14K-Prompt Agentic `reasoning_effort: high` Tuning (2026-12-12)

Live agent turns in `omp` (`prompt=12,902 tok`, `tools=12`, `reasoning_effort: high`, sampled `temp=0.6` + `presence=1.5`) averaged **40–48 tok/s** during `<think>` prose. A 3-round A/B sweep at **14,140 prompt tokens** (realistic system prompt + tool guidelines + NEON DRIFT coding task) isolated the exact causes and recovered **+45–54%** decode speed on deep thinking plus **100+ tok/s** on both live `omp` and sampled code:

| Run | Config (`RustingStrata` Vulkan, 128K `q4` host-KV) | GPU Experts | 14K `high` Thinking | 14K Prefill | Short Code (`temp=0` / `0.6`) | Draft Accept | Looped? |
|---|---|---:|---:|---:|---:|---:|---|
| 5.1 | Baseline: `chunk 1024`, `mtp 5`, `adapt=1`, `temp=0.6`, `pres=1.5` | 6,980 | 48.0 tok/s *(1K)* | 559.7 | — | 54.6% | No (`max12g=1`) |
| 5.2 | `STRATA_MTP_ADAPT=0`, `chunk 1024`, `mtp 5`, `temp=0.6`, `pres=1.5` | 6,980 | 40.0 tok/s *(1K)* | 575.8 | — | 33.2% | No (proves `adapt=1` is essential on partial MoE!) |
| 5.3 | `STRATA_MTP_ADAPT=1`, `chunk 1024`, `mtp 5`, `--think-temp 0` | 6,980 | **71.3 tok/s** *(1K)* | 577.4 | — | 60.9% | No (`max12g=1`) |
| 5.4 | `STRATA_MTP_ADAPT=1`, `chunk 1024`, **`--mtp 3`**, `--think-temp 0` | 7,033 (+53) | **73.8 tok/s** *(1K)* | 579.1 | — | 66.9% | No (`max12g=1`) |
| 5.5 | `STRATA_MTP_ADAPT=1`, `chunk 1024`, `mtp 2`, `temp=0.6`, `pres=1.5` (pure sampled) | 7,037 | 55.2 tok/s *(1K)* | 578.9 | 100.1 / — | 58.5% | No |
| 5.6 | `STRATA_MTP_ADAPT=1`, `chunk 1024`, `mtp 3`, `temp=0.6`, `pres=0.0` (pure sampled) | 7,033 | 65.7 tok/s *(1K)* | 578.7 | 86.2 / — | 65.8% | No |
| 5.7 | `chunk 1024`, `mtp 3`, `--think-temp 0`, `pres=0.0` *(2,500-tok stress)* | 7,033 | 67.5 tok/s *(2.5K)* | 577.6 | 79.4 / 77.9 | 63.6% | No (`max12g=1`) |
| 5.8 | `chunk 512`, `mtp 5`, `--think-temp 0`, `pres=0.0` *(2,500-tok stress)* | 7,109 | 62.2 tok/s *(2.5K)* | 428.7 | 90.1 / 83.2 | 54.1% | No (`max12g=1`) |
| 5.9 | `chunk 512`, `mtp 3`, `temp=0.6`, `pres=0.0` (pure sampled, 2.5K stress) | **7,158** | 64.7 tok/s *(2.5K)* | 429.6 | **106.2** / 91.9 | 63.5% | No (`max12g=1`) |
| 5.10 | `chunk 512`, `mtp 3`, `--think-temp 0`, `pres=0.5` | 7,158 | 69.4 *(2.5K)* · 71.3 *(1.5K)* | 429.3 | 98.9–105.1 / 82.7–103.2 | 63–84% | **FAIL on `opencode` (32,768-tok greedy loop!)** — `verify_greedy` skips penalties! |
| **5.11** | **FINAL WINNER (`--chunk 512 --mtp 3 --reasoning-effort high --temp 0.6 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3`)** | **7,158 (+178)** | **64.4 tok/s** *(2.5K live)* | 414.8 | **93.6–106.2 / 91.9–97.7** | **70–84%** | **0 loops across ALL 5 harnesses!** |

**Live 5-harness audit on Run 5.11 (`http://127.0.0.1:8080`, all `reasoning_effort: high`, thinking blocks verified ON, 0 loops):**
- **Pi (`pi-qwen4.cmd`, `prompt=14,908 tok`, 28 tools):** **`72.1 tok/s`** (`14,864` KV-cached turn 2 -> `66.8 tok/s`, `has_thinking_block=True`, `finish=stop`).
- **opencode (`agent qwen4`, `prompt=15,200 tok`, 12 tools):** **`90.3–91.4 tok/s`** (`15,156` KV-cached turn 2, `has_thinking_block=True`, `finish=stop` — 32K loop completely gone!).
- **Hermes (`model qwen4`, `prompt=24,198 tok`, 32 tools, 2,638 out):** **`72.5 tok/s`** at 24K depth (`70.0%` accept, `98.6%` expert hit, `finish=stop`).
- **omp (default tools ON, `prompt=10,671 tok`, 11 tools):** **`93.3 tok/s`** (`99.5 tok/s` @ 3.1K, thinking verified via `--print-thoughts`, `finish=stop`).
- **Claude Code (`claude-qwen4.cmd`, `/v1/messages`, `prompt=20,412 tok`, 23 tools):** **`90.6–92.0 tok/s`** at 20K depth (`has_thinking_block=True`, `98.4–99.2%` expert hit, `finish=stop`).

---

## Phase 6 — Vulkan 1.3 GPU `topk_rows.spv` Shader + Engine Patch (`81.7–111.1 tok/s` Live Across All 5 Harnesses!)

Seed-locked (`seed=42`) profiling at 14K context showed pure `temp=0.6` sampling spent **4.6–10.0 ms/step** copying 4 MB of 248K f32 logits over PCIe and scanning them on CPU, while `adaptive_draft_len` collapsed `--mtp 3` straight to `k_eff = 1` below 91.7% hits and 128 MiB WDDM slack left VRAM unused.

We built [`patches/topk_rows.comp`](../patches/topk_rows.comp) → [`patches/topk_rows.spv`](../patches/topk_rows.spv) + [`patches/rustingstrata-rdna2-topk-and-headroom.patch`](../patches/rustingstrata-rdna2-topk-and-headroom.patch) (`vulkan_topk_rows_matches_cpu` verified **100% bit-for-bit exact** on RX 6750 XT hardware across 4 × 248,320 logits including ties and adversarial single-thread top-14 refill):
- Extracts top-32 `(token_id, logit)` per verify row on GPU (reusing existing `XQ` scratch, **0 extra VRAM**) and copies **1 KB** instead of **4 MB** over PCIe.
- Runs exact `Sampler::cands_from_topk` (`temp=0.6`, `top_k=20`, `top_p=0.95`, `min_p=0.01`, DRY `0.8/3`) over 32 floats instead of 248,320 floats (exact bit-for-bit distribution whenever `top_k + dry.len() <= 32`, with automatic full-row fallback otherwise).
- Adds zero-clone `verify_flat` / in-place `pick_mut` / `accept_mut`, zero-alloc `dry_penalties`, graded `STRATA_MTP_ADAPT_THRESH=10,8`, and `STRATA_WDDM_SLACK_MB=32` (+ `STRATA_HA_NO_STAGE=1` + `STRATA_VK_NO_COND=1` -> **7,308 / 10,496 GPU experts**, +328 more in VRAM, 0 OOMs).

### Seed-Locked (`seed=42`) A/B Proof (`STRATA_NO_GPU_TOPK=1` vs GPU `topk_rows.spv` ON)

| Run | Config (`7,308` GPU experts, `chunk 512`, `temp=0.6`, DRY `0.8/3`, NO `--think-temp 0`) | 14K Sampled `high` (`1,024` tok) | Short Sampled Code (`temp=0.6`) | Short Greedy Code (`temp=0`) |
|---|---|---:|---:|---:|
| 6.1 | `STRATA_NO_GPU_TOPK=1`, `mtp 3`, `thresh=11,11` | 51.5 tok/s (`34.1 ms/step`) | 77.5 tok/s (`40.1 ms/step`) | 95.3 tok/s |
| 6.2 | **GPU `topk_rows.spv` ON**, `mtp 3`, `thresh=11,11` | **57.0 tok/s** (`29.5 ms/step`, **-4.6 ms/step**) | **100.1 tok/s** (`30.1 ms/step`, **+29.2%!**) | 98.7 tok/s |
| **6.3** | **GPU `topk_rows.spv` ON, `mtp 3`, `thresh=10,8` (LIVE DEFAULT)** | **62.6 tok/s** (**+21.6%** vs 6.1!) | **92.8–100.1 tok/s** | **118.8 tok/s** |
| 6.4 | GPU `topk_rows.spv` ON, `mtp 4`, `thresh=10,8` | 54.6 tok/s | **100.3 tok/s** | **124.7 tok/s** |

### Live 5-Harness Verification on Run 6.3 (`http://127.0.0.1:8080`, `reasoning_effort: high`, pure sampled `temp=0.6` + DRY `0.8/3`)

| Harness | Real Prompt + Tools | Output & Exit | **Measured Decode** | Draft Accept | Expert Hit |
|---|---:|---|---:|---:|---:|
| **Claude Code** (`claude-qwen4.cmd`, `/v1/messages`) | **20,412 tok** · 23 tools | `180 tok` · `exit=0` · `finish=stop` | **111.1 tok/s** | 86.7% | 98.5% |
| **opencode** (`agent qwen4`) | **15,200 tok** · 12 tools | `240 tok` · `exit=0` · `finish=stop` | **100.4 tok/s** | 81.5% | 97.7% |
| **omp** (default tools ON) | **10,671 tok** · 11 tools | `698 tok` · `exit=0` · `finish=stop` | **90.3 tok/s** | 72.7% | 98.4% |
| **Hermes** (`model qwen4`) | **24,198 tok** · 32 tools | `1,213 tok` · `exit=0` · `finish=stop` | **83.9 tok/s** | 71.5% | 98.5% |
| **Pi** (`pi-qwen4.cmd`) | **14,908 tok** · 28 tools | `226 tok` · `exit=0` · `finish=stop` | **81.7 tok/s** *(cold turn 1)* | 78.5% | 91.1% |

---

## Phase 7 — `v1.8.4` Vulkan Kernel Fusions + Deep-Context (25K–114K) All-VRAM 128K `q4` KV Breakthrough (2026-12-13)

### 7A. Short-Context `v1.8.4` + HC Fusions + `moe_gemv_q` + `STRATA_MTP_SHORT_MAX=96000` (`seed=42`, 1024 tok, host-KV `6,888` exp)

| Build (`--ctx 131072`, `temp=0.6`, `answer-temp=0.25`, DRY `0.8/3`) | Breakout Code | Space Invaders Code | Raft `high` `<think>` | 3-Prompt Mean | vs `ca1ec6f` |
|---|---:|---:|---:|---:|---:|
| Baseline (`ca1ec6f` + `topk_rows`, LTO) | 71.6 tok/s | 87.2 tok/s | 45.5 tok/s | **68.1 tok/s** | — |
| Upstream `v1.8.4` (`1430b05` + our 4 PRs, multi-token AVX2 CPU MoE) | 98.8 tok/s | 107.3 tok/s | 76.2 tok/s | **94.1 tok/s** | +38.2% |
| + `moe_gemv_q` ballot + `nsb=2` preload + `rpw=8192/cols` + HC fusions + DeltaNet `l2_norm` batch | 117.9 tok/s | 131.9 tok/s | 75.6–82.4 tok/s | **108.5–110.3 tok/s** | +59–62% |
| + Lossless `STRATA_MTP_SHORT_MAX=96000` (`-36.8%` `MTP lm_head`) | **119.3 tok/s** | **133.6 tok/s** | **82.4–83.6 tok/s** | **111.8–112.4 tok/s** | **+64.2–65.1%** |

### 7B. Deep-Context (25K–55K–114K) Profiling & All-VRAM 128K `q4` KV Fix

Profiling a real 24K–52K Pi coding session showed step latency jumping from `~27–28 ms/step` (1K) to `41.6–46.4 ms/step` at 25K–52K context. Hardware profiling (`STRATA_VK_PROF=1` + `vulkan_attn_decode_bench`) isolated 4 root causes:
1. **AMD Vega `gqa1` workaround pinned RDNA2 wave32 to `G=1` (8× KV reads), while `G=8` at `hd=256` spilled VGPRs (`1.63–1.77×` slower than `G=4`)** → narrowed `gqa1` to `wave64` off-RADV + capped AMD `g_max = 1024` (`G=4` for `hd=256`).
2. **`STRATA_KV_HOST=all` became a PCIe bottleneck past ~20K:** `blk.40` (dense MTP head) attends all 25K–128K tokens `3×/step`, and 10 QSA layers do `4 × 2,048` scattered KV gathers/step. Moving 128K `q4` KV (`720 MiB`) into VRAM with `G=4` cut attention **`4.2–5.1×`** (`blk.40` 25K: `1,115.9 → 262.1 µs`; `blk.40` 50K: `2,260.6 → 474.6 µs`; QSA `nt=4`: `533.0 → 104.2 µs`).
3. **`note_short_tokens` cumulative `short_oob > 4` disabled the 96K shortlist** on any 25K–128K code prompt with ≥5 Unicode symbols (`1,719 → 953 µs`) → replaced with `> 5%` prompt ratio + 64-token sliding bitmask.
4. **`qsa_select.comp` single-bank LDS contention + serial thread-0 walk** → 8-banked `hist[8 * 256]` + parallel `block_scan` (**`2.9–6.3×` faster**: `62.1 → 7.0–9.8 µs` @ 2K, `59.5 → 12.5 µs` @ 25K, `57.2 → 19.9 µs` @ 50K).

| Config (Native LTO, `--ctx 131072`, `temp=0.6`, DRY `0.8/3`, `seed=42`) | GPU Experts | WDDM VRAM (`Local / NonLocal`) | 28K Code (`ms/step`) | 28K `high` (`ms/step`) | 55K `high` (`ms/step`) | 28K / 114K Prefill |
|---|---:|---|---:|---:|---:|---:|
| Old Live (`STRATA_KV_HOST=all`, `G=1`, `SLACK=512`) | 6,888 | `10,535 / 856.5 MiB` | 90.4 (`36.6 ms`) | 49.8 (`43.3 ms`) | *(Pi live: `45–48 ms`)* | 294.5 / 148.1 pp/s |
| All-VRAM `SLACK=256` *(WDDM spilled 263 MiB!)* | 6,417 | `10,522 / 327.7 MiB` *(spill!)* | 94.4 (`33.5 ms`) | 60.9 (`34.1 ms`) | — | 330.9 / — pp/s |
| **LIVE WINNER: All-VRAM 128K `q4` KV (`G=4`, `8-bank qsa_select`, `SLACK=512`)** | **6,195** | **`10,537 / 64.5 MiB` (0 spill)** | **93.3–96.9** *(103.1 pk, `33.0 ms`)* | **60.0** *(`32.3 ms`, **-25.4%!**)* | **61.6** *(**72.6 pk**, `38.3 ms`)* | **328.7 / 215.7 pp/s** *(+45.6%!)* |

**Live `:8080` verification on the new All-VRAM 128K default:**
- **1K warm sampled code:** Breakout **`105.8 tok/s`** (`120.6` peak), Space Invaders **`123.9 tok/s`** (`133.7` peak, `27.3 ms/step`).
- **28K warm multi-turn:** Code **`93.3–96.9 tok/s`** (`103.1` peak), `high` `<think>` **`60.0 tok/s` @ `32.3 ms/step`** (**-25.4%** step latency vs old `43.3 ms/step`), prefill **`328 pp/s`**.
- **55K deep context:** `high` `<think>` **`61.6 tok/s`** (peaking **`72.6 tok/s`**, `38.3 ms/step`), prefill **`278.6 pp/s`**.
- **113,907-tok NIAH:** **`PASS=True`** (`COBALT-128K-SIGNAL-8492`), **`215.7 pp/s`** (**+45.6%** over old `148.1 pp/s`), **`54.0 tok/s`** decode, `Local=10,537.4 MiB / NonLocal=64.5 MiB` (**0 MiB spill**).
- **Streaming `todo` tool call (`high`) & Anthropic `/v1/messages`:** both `PASS` (`json_valid=True`, `ok=True`).
