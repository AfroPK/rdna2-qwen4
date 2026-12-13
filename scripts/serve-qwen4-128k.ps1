<#
.SYNOPSIS
  Starts Qwen4-35B-A3B on AMD RDNA2 (Vulkan) with tuned 128K settings reaching 96-105+ tok/s.

.PARAMETER Profile
  balanced        : (Default) Patched Vulkan all-VRAM 128K q4 KV + wave32 G=4 GQA + 8-banked qsa_select + HC fusions
                    + moe_gemv_q ballot/preload/rpw + GPU topk_rows + chunk 512 + mtp 3 + STRATA_WDDM_SLACK_MB=512
                    + STRATA_MTP_ADAPT_THRESH=7,5 + STRATA_MTP_SHORT_MAX=96000 + tail-skip 7 + reasoning-effort high + DRY 0.8/3.
                    Measured RX 6750 XT @ 128K (6,195/10,496 GPU experts, 0 MiB WDDM spill):
                    1K code 105.8-123.9 tok/s (133.7 peak), 28K code 93.3-96.9 tok/s (103.1 peak),
                    28K high 60.0 tok/s (32.3 ms/step vs old 43.3 ms/step, -25.4%), 55K high 61.6 tok/s (72.6 peak, 38.3 ms/step),
                    28K prefill 328 pp/s.
  fast-prefill    : all-VRAM 128K q4 KV + chunk 1024 + mtp 3 + tail-skip 7 + reasoning-effort high + temp 0.6 + DRY 0.8/3.
  strict-lossless : all-VRAM 128K q4 KV + chunk 1024 + mtp 3 + full 8/8 expert routing (no tail-skip).
  max-decode      : Short-context (<16K) host-RAM KV mode (STRATA_KV_HOST=all + STRATA_HA_NO_STAGE=1, ~6,888 GPU experts).
                    Fastest at 1K-8K (119-133.6 code / 82-83.6 high); slower than all-VRAM KV at 25K-55K+ deep context.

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
Remove-Item "Env:STRATA_KV_HOST"     -ErrorAction SilentlyContinue
Remove-Item "Env:STRATA_HA_NO_STAGE" -ErrorAction SilentlyContinue

$chunk = 512
$tailSkip = 7

switch ($Profile) {
  "balanced" {
    # All-VRAM 128K q4 KV (zero PCIe KV traffic + wave32 G=4 GQA: 4.2-5.1x faster attention at 25K-128K!)
    $chunk = 512
    $tailSkip = 7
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
    # Short-context (<16K) host-RAM KV mode (+693 GPU experts, slower at 25K-55K+ deep context)
    $chunk = 512
    $tailSkip = 7
    $env:STRATA_KV_HOST     = "all"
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
  "--thinking-budget", "32768",
  "--temp", "0.6",
  "--answer-temp", "0.25",
  "--top-k", "20",
  "--top-p", "0.95",
  "--min-p", "0.01",
  "--presence-penalty", "0.0",
  "--dry-multiplier", "0.8",
  "--dry-allowed-length", "3",
  "--max-tokens", "65536"
)

if ($tailSkip -gt 0) {
  $argsList += @("--tail-skip", "$tailSkip")
}

Write-Host "Starting Qwen4-35B-A3B on RustingStrata Vulkan [$Profile] -> http://${BindHost}:${Port} (ctx=$Ctx, chunk=$chunk, tail-skip=$tailSkip)" -ForegroundColor Green
& $RustingStrataExe @argsList
