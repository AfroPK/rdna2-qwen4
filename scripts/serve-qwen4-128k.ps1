<#
.SYNOPSIS
  Starts Qwen4-35B-A3B on AMD RDNA2 (Vulkan) with tuned 128K settings reaching 96-105+ tok/s.

.PARAMETER Profile
  balanced        : (Default) Patched Vulkan GPU topk_rows + chunk 512 + mtp 3 + STRATA_HA_NO_STAGE=1 + STRATA_VK_NO_COND=1
                    + STRATA_WDDM_SLACK_MB=512 + STRATA_MTP_ADAPT_THRESH=7,5 + tail-skip 7 + reasoning-effort high + DRY 0.8/3.
                    Measured RX 6750 XT @ 128K (7,308/10,496 GPU experts, 0 loops across all 5 harnesses):
                    Pi 81.7 @ 14.9K, opencode 100.4 @ 15.2K, Hermes 83.9 @ 24.2K, omp 90.3 @ 10.7K, Claude Code 111.1 @ 20.4K,
                    100.1 tok/s sampled code, 118.8 tok/s greedy code.
  fast-prefill    : chunk 1024 + mtp 3 + KV prefill staging ON + tail-skip 7 + reasoning-effort high + temp 0.6 + DRY 0.8/3.
                    Measured RX 6750 XT @ 128K: 579 tok/s 14K prefill (261 tok/s @ 114K NIAH PASS).
  strict-lossless : chunk 1024 + mtp 3 + KV prefill staging + full 8/8 expert routing (no tail-skip).
                    Measured RX 6750 XT @ 128K: 91.4-94.2 tok/s unseen code, 66.1 tok/s prose,
                    261 tok/s prefill & 51.1 tok/s decode at 114K context (NIAH PASS).
  max-decode      : chunk 512 + mtp 3 + STRATA_HA_NO_STAGE=1 + tail-skip 7.
                    Measured RX 6750 XT @ 128K: 95.6-106.2 tok/s unseen code, 72.5-75.7 tok/s prose,
                    148 tok/s prefill & 55.4 tok/s decode at 114K context (NIAH PASS).

.EXAMPLE
  .\scripts\serve-qwen4-128k.ps1
  .\scripts\serve-qwen4-128k.ps1 -Profile strict-lossless -Port 8080
  .\scripts\serve-qwen4-128k.ps1 -Profile max-decode -Ctx 131072
#>
[CmdletBinding()]
param(
  [ValidateSet("balanced", "fast-prefill", "strict-lossless", "max-decode")]
  [string]$Profile = "balanced",
  [string]$RustingStrataExe = "C:\Tools\rustingstrata-main\target\release\rustingstrata.exe",
  [string]$ModelPath = "C:\models\ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
  [string]$PlePath = "C:\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
  [string]$BindHost = "127.0.0.1",
  [int]$Port = 8080,
  [int]$Ctx = 131072,
  [int]$Threads = 8,
  [string]$Alias = "qwen4-35b-iq3xxs-local"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $RustingStrataExe)) { throw "Binary not found: $RustingStrataExe (run scripts\build-rustingstrata.ps1)" }
if (-not (Test-Path $ModelPath))        { throw "Model shard 1 not found: $ModelPath (run scripts\download-model.ps1)" }
if (-not (Test-Path $PlePath))          { throw "PLE shard 2 not found: $PlePath (run scripts\download-model.ps1)" }

# Core RDNA2 Vulkan optimizations (tested on RX 6750 XT gfx1031, Adrenalin 26.11.2)
$env:STRATA_VK_NO_COOP       = "1"    # Avoid slower cooperative-matrix fallback path on RDNA2
$env:STRATA_KV_HOST          = "all"  # Keep 128K q4 KV (~720 MiB) in host GTT RAM -> +650 GPU experts
$env:STRATA_VK_DP4           = "0"    # CRITICAL (+28%): float GEMM beats int8 DP4a on RDNA2 Vulkan
$env:STRATA_VK_NO_TQ         = "1"    # Avoid async transfer-queue stalls on Windows AMD Vulkan
$env:STRATA_VK_NO_COND       = "1"    # Skip 40x per-layer conditional rendering stalls on NVMe/resident experts
$env:STRATA_VK_PRIORITY      = "high" # High compute queue priority
$env:STRATA_NO_PAGEOUT       = "1"    # Prevent OS working-set trimming of resident host expert pages
$env:STRATA_MOE_PREFETCH     = "1"    # Prefetch next layer's experts into RDNA2's 96 MB Infinity Cache
$env:STRATA_WDDM_SLACK_MB    = "512"   # Zero WDDM PCIe VRAM spill even with desktop/Parsec/Sunshine (+16-29% vs slack=32 spill)
$env:STRATA_MTP_ADAPT_THRESH = "7,5"   # Graded partial-MoE MTP depth (>=7 -> 3, >=5 -> 2, <5 -> 1) keeps <think> fast
$env:STRATA_MTP_SHORT_MAX    = "96000" # Lossless 94.5K English/code MTP shortlist (-36.8% MTP lm_head GPU time, auto-fallback)
$env:STRATA_NO_UPDATE_CHECK  = "1"
Remove-Item "Env:STRATA_HA_NO_STAGE" -ErrorAction SilentlyContinue

$chunk = 512
$tailSkip = 7

switch ($Profile) {
  "balanced" {
    $chunk = 512
    $tailSkip = 7
    $env:STRATA_HA_NO_STAGE = "1"
  }
  "fast-prefill" {
    $chunk = 1024
    $tailSkip = 7
  }
  "strict-lossless" {
    $chunk = 1024
    $tailSkip = 0
  }
  "max-decode" {
    $chunk = 512
    $tailSkip = 7
    $env:STRATA_HA_NO_STAGE = "1"
  }
}

$argsList = @(
  "serve",
  "--model", $ModelPath,
  "--ple", $PlePath,
  "--alias", $Alias,
  "--gpu", "--backend", "vulkan",
  "--addr", "${BindHost}:${Port}",
  "--ctx", "$Ctx",
  "--kv", "q4",
  "--chunk", "$chunk",
  "--mtp", "3",
  "--spec-type", "suffix,ngram-simple",
  "--fast-cpu",
  "--threads", "$Threads",
  "--cache-ram", "2048",
  "--no-webui",
  "--reasoning-effort", "high",
  "--temp", "0.6",
  "--answer-temp", "0.25",
  "--top-k", "20",
  "--top-p", "0.95",
  "--min-p", "0.01",
  "--presence-penalty", "0.0",
  "--dry-multiplier", "0.8",
  "--dry-allowed-length", "3",
  "--max-tokens", "32768"
)

if ($tailSkip -gt 0) {
  $argsList += @("--tail-skip", "$tailSkip")
}

Write-Host "Starting Qwen4-35B-A3B on RustingStrata Vulkan [$Profile] -> http://${BindHost}:${Port} (ctx=$Ctx, chunk=$chunk, tail-skip=$tailSkip)" -ForegroundColor Green
& $RustingStrataExe @argsList
