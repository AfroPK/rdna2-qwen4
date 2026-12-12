# December 2026 RDNA2 Inference Engine Research (`Qwen4-35B-A3B`)

This document records the complete landscape survey and hands-on testing performed on **2026-12-11** for running **Qwen4-35B-A3B** (`qwen4exp`: 40 trunk layers = 30 Gated DeltaNet + 10 QSA top-512 sparse attention, 256 experts top-8, embedded MTP `blk.40`, 10.73 GiB PLE n-gram table) on **AMD RDNA2 (`gfx1031`, RX 6750 XT, 12 GB VRAM)** at **>= 128K context**.

---

## 1. Engines Installed & Benchmarked Hands-On

### 1.1 `RustingStrata` (`RustingStudio/RustingStrata`) — **CHAMPION**
- **Versions tested:** Prebuilt `v1.8.2` (Dec 9) and native Zen 3 source build of `main` @ `ca1ec6f` (Dec 11, includes PR #364 HIP FMA, PR #366 MTP CPU pause fix, PR #370 CPU worker fix, and **PR #372 Vulkan `STRATA_KV_HOST`**).
- **Why Vulkan crushed HIP on RDNA2:**
  - **Windows HIP (ROCm 7.2):** `hipblasGemmEx_v2` missing -> fell back to dot2 kernel (`45.3` code / `39.9` prose).
  - **Windows HIP (ROCm 10.2 DLLs from PolyStrata `hip-rdna2`):** Clean `hipblasGemmEx`, reached `50.2` code (`57.5` peak) / `43.0` prose, **but** Windows WDDM HIP rejects `STRATA_KV_HOST=all` (`mapped host memory has a device address other than its host one`).
  - **Windows Vulkan + `STRATA_KV_HOST=all` + `STRATA_VK_DP4=0`:**
    - `STRATA_KV_HOST=all` works natively over Vulkan GTT host-visible buffers, keeping the entire 720 MiB 128K `q4` KV cache in host RAM with virtually zero decode penalty across 6K -> 48K (`46.6 -> 46.7 tok/s`) and **51–55 tok/s** even at **113,907 tokens**.
    - Disabling Vulkan int8 DP4a (`STRATA_VK_DP4=0`) immediately boosted decode by **+28%** because RDNA2 (`gfx1031`) runs float/FP16 GEMM much faster than int8 DP4a in Vulkan compute shaders.
    - Adding `STRATA_VK_NO_COOP=1`, `STRATA_VK_NO_TQ=1`, `STRATA_VK_PRIORITY=high`, `STRATA_NO_PAGEOUT=1`, `STRATA_MOE_PREFETCH=1` (96 MB Infinity Cache), `--chunk 1024`, `--mtp 5`, `--spec-type suffix,ngram-simple`, `--fast-cpu`, and `--tail-skip 7` pushed unseen code to **96.9–102.5 tok/s** (**105.9 tok/s** @ `chunk 512`), warm code to **101.3–131.1 tok/s**, and unseen prose to **77.0 tok/s**.
- **API completeness:** Native `GET /health`, `GET /v1/models`, `GET /props`, `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/vram`. No `/v1/responses` (required switching `omp` from `openai-responses` to `openai-completions`).

### 1.2 `PolyStrata` (`simplexai-labs/PolyStrata` `v0.2.20-poly.13`)
- **Build tested:** Prebuilt `strata-poly-windows-x64-hip-rdna2-71eddb27e6111acd.zip` (bundles ROCm 10.2 `rocm/bin/*.dll` + `blas_lib_gfx1031.kpack` + `profiles/qwen4exp-40x256.prof`), driven by `terminal/serve/server.py` @ `0903bdb`.
- **Strengths:**
  - **BasinKV** (`sphere` / `wht_int4`) compresses 128K KV cache into just **122–134 MiB** of GPU VRAM!
  - Strong prefill (`784.3 tok/s` at 6K NIAH, PASS).
  - Supports `--cold-lut`, `--defer-rank`, `--vram-reserve-mib`, and DFlash2 (`--draft-model`, `--draft-vocab-file`, `--draft-head-q4`).
- **Measured 128K speed:**
  - MTP + `--cold-lut` + `--defer-rank 4` + BasinKV: `code_lru` **53.8 tok/s**, `code_json` **53.8 tok/s**, `prose_raft` **41.5 tok/s**, `6K NIAH` **PASS** (`41.3 tok/s` decode).
  - DFlash2 (`model.safetensors`, `2.34 ms/round`): `43.3 tok/s` code, `42.5 tok/s` prose (slower than MTP due to 659 MiB VRAM occupied by draft model + 8-token verify CPU misses).
- **Quirks encountered:**
  - Auto-enabled `--ple-direct` on Windows (caused ~585 ms SSD stalls); disabled with `STRATA_POLY_WIN_DIRECT=0`.
  - `--attn-requant` is Inkling-2-only (rejected on `qwen4exp`).
- **Verdict:** Very polished runner-up and great source of standalone ROCm 10.2 `gfx1031` DLLs, but ~1.9× slower in decode than `RustingStrata` Vulkan.

### 1.3 `llama.cpp` (`ggml-org/llama.cpp` `b13171`, Dec 11)
- **Build tested:** Official `llama-b13171-bin-win-rocm-10.0-x64.zip` with TheRock 10.2 `gfx1031`-compatible DLLs (`amdhip64_7.dll`, `rocblas`, `.kpack`) copied in from PolyStrata `hip-rdna2`. Detected `ROCm0: AMD Radeon RX 6750 XT (12272 MiB, 12130 MiB free)`.
- **Measured 128K speed (`q4_0` KV, `--flash-attn on`, `--load-mode none --lazy-mode on`):**
  - `--n-cpu-moe 30 --moe-cache-mib 1000 --spec-type draft-mtp --spec-draft-n-max 3`: `code_lru` **47.7 tok/s**, `code_json` **46.0 tok/s**, `prose_raft` **34.0 tok/s**, `niah_6000` (8,833 tok) **PASS** (`780.6 tok/s` pp, **32.6 tok/s** decode).
  - `--n-cpu-moe 28 --moe-cache-mib 1000 --spec-type draft-mtp,ngram-simple --spec-draft-n-max 3`: `code_lru` **49.5 tok/s**, `code_json` **48.4 tok/s**, `prose_raft` **36.2 tok/s**.
- **Verdict:** Reliable fallback and fast 8K prefill (`781 tok/s`), but half the decode speed of `RustingStrata` Vulkan at 128K.

### 1.4 `ik_llama.cpp` (`ikawrakow/ik_llama.cpp` `528fc2a`, Dec 11)
- **Why tested:** Merged Qwen4 (`#3083`), DFlash2 (`#3103`), and MoE expert cache (`#3142`, `--moe-cache-policy classlru`), plus Zen 3 AVX2 runtime repacking (`-rtr`).
- **Build findings on RDNA2:**
  - `ik_llama.cpp` does **not** ship a `ggml-vulkan` backend on this branch.
  - Built in **WSL2 Ubuntu 26.04** against custom `librocdxg` + `hsa-runtime` (`/opt/rocdxg-rdna2`, `gfx1031` verified).
  - Upstream `main` failed HIP compilation on 3 CUDA-only spots (`nt4-common.cuh` included `<cuda_runtime.h>` instead of `"common.cuh"`, `vendors/hip.h` shadowed ROCm's 3-arg `__shfl_sync` / `__shfl_xor_sync`, and `nt-mmvq.cuh` called raw `__dp4a` instead of `ggml_cuda_dp4a`). Fixed cleanly via [`patches/ik_llama-rocm-gfx1031.patch`](../patches/ik_llama-rocm-gfx1031.patch) and linked `llama-server` cleanly for `gfx1031`!
- **Measured 128K speed in WSL2:**
  - `-cmoe --moe-cache-mib 6500 --moe-cache-policy classlru -dple -rtr`: **8.7 tok/s**.
  - `-ncmoe 28 --moe-cache-mib 1000 --moe-cache-policy classlru -dple -rtr --spec-type suffix --spec-type mtp:n_max=3`: `code_lru` **16.4 tok/s**, `prose_raft` **12.6 tok/s** (70% draft acceptance, bottlenecked by WSL2 `rocdxg` PM4 emulation and `/mnt/c` 9p random PLE reads).
- **Verdict:** Worth documenting our HIP build fix for Linux native ROCm testers, but not competitive on Windows/WSL2 RDNA2.

---

## 2. DFlash2 Speculative Decoding Investigation

Downloaded `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.74 GiB` safetensors, auto-converted to `400.7 MiB` `model-dflash-q8_0.gguf` by RustingStrata) and tested it in **both** PolyStrata and RustingStrata:

- **PolyStrata HIP (`model.safetensors`, `2.34 ms/round`):** `43.3 tok/s` code, `42.5 tok/s` prose (slower than MTP's `53.8 tok/s`).
- **RustingStrata Vulkan (`STRATA_DFLASH_BLOCK=4`, `STRATA_VK_DP4=0`):** `46.4 tok/s` code, `33.5 tok/s` prose (28–40% acceptance — less than half the speed of embedded MTP-5 + `suffix,ngram-simple`).
- **Root cause on 12 GB VRAM:** On a 12 GB card where ~7,000 of 10,496 MoE experts fit in VRAM, a 400–659 MiB external draft model evicts ~400–650 experts, dropping the GPU expert hit rate. Verifying 4–8 draft tokens in parallel then triggers far more unique CPU expert misses per step, destroying net tok/s. **Embedded MTP (`blk.40`) + `suffix,ngram-simple` uses zero extra draft-model VRAM and wins by ~2×.**

---

## 3. Engines Evaluated & Ruled Out for RDNA2 (`gfx1031`)

| Project | Reason Ruled Out on RDNA2 12 GB |
|---|---|
| `Betelgeuse-AI/Betelgeuse` | BasinKV and NVFP4 kernels are CUDA SM86+ only (no AMD/Vulkan path). |
| `rizagp/inferzero` | Intel Arc Level Zero backend only. |
| `hibobmaster/9070XT-Qwen4-35B-A3B-EXL3` | Targets RDNA4 (`gfx1201`) WMMA instructions + 16 GB VRAM EXL3 pack. |
| `MrLordCat/llama.cpp-rdna-lab` | Targets RDNA4 16 GB Vulkan FP8 paths. |
| `warpfront/hipfire` (`v0.4.8`) | Supports `qwen3.8:flash-next`, does not support `qwen4exp` (Qwen4-35B-A3B) yet. |
| `strata-q4-lite` Compact | Previously tested on this RX 6750 XT: ~9 tok/s decode. |
