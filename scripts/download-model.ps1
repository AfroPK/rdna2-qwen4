<#
.SYNOPSIS
  Downloads Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS (shard 1) and the Unsloth PLE n-gram table (shard 2),
  then creates an NTFS hardlink so split-GGUF engines open both shards seamlessly.

.DESCRIPTION
  Runs downloads SEQUENTIALLY on purpose: parallel hf_xet downloads contend on the local Xet cache lock
  and stall or retry repeatedly. Requires the Hugging Face CLI (`hf`, installed via `pip install huggingface-hub`).

.EXAMPLE
  .\scripts\download-model.ps1 -ModelsDir C:\models
#>
[CmdletBinding()]
param(
  [string]$ModelsDir = "C:\models"
)

$ErrorActionPreference = "Stop"

$hf = Get-Command hf -ErrorAction SilentlyContinue
if (-not $hf) {
  throw "Hugging Face CLI ('hf') not found in PATH. Install with: pip install -U huggingface-hub"
}

$env:HF_XET_HIGH_PERFORMANCE = "1"

$istaDir    = Join-Path $ModelsDir "ISTA-DASLab\Qwen4-35B-A3B-GSQ-RCO-GGUF"
$unslothDir = Join-Path $ModelsDir "unsloth\Qwen4-35B-A3B-GGUF"
$shard1     = Join-Path $istaDir "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
$pleTarget  = Join-Path $unslothDir "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
$shard2Link = Join-Path $istaDir "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"

New-Item -ItemType Directory -Force -Path $istaDir, $unslothDir | Out-Null

Write-Host "[1/3] Downloading ISTA-DASLab GSQ-RCO IQ3_XXS shard 1 (~14.47 GiB)..." -ForegroundColor Cyan
& hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF `
  "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  --local-dir $istaDir
if ($LASTEXITCODE -ne 0) { throw "Shard 1 download failed (exit $LASTEXITCODE)" }

Write-Host "[2/3] Downloading Unsloth PLE n-gram table shard 2 (~10.73 GiB)..." -ForegroundColor Cyan
& hf download unsloth/Qwen4-35B-A3B-GGUF `
  "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" `
  --local-dir $unslothDir
if ($LASTEXITCODE -ne 0) { throw "Shard 2 (PLE) download failed (exit $LASTEXITCODE)" }

# Flatten UD-IQ4_XS subfolder if hf placed it nested
$nestedPle = Join-Path $unslothDir "UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
if ((Test-Path $nestedPle) -and (-not (Test-Path $pleTarget))) {
  Move-Item -Force $nestedPle $pleTarget
}

if (-not (Test-Path $shard1))    { throw "Missing shard 1: $shard1" }
if (-not (Test-Path $pleTarget)) { throw "Missing PLE shard 2: $pleTarget" }

Write-Host "[3/3] Hardlinking PLE shard 2 next to shard 1 (zero extra disk space)..." -ForegroundColor Cyan
if (Test-Path $shard2Link) { Remove-Item -Force $shard2Link }
New-Item -ItemType HardLink -Path $shard2Link -Target $pleTarget | Out-Null

$s1 = [math]::Round((Get-Item $shard1).Length / 1GB, 2)
$s2 = [math]::Round((Get-Item $pleTarget).Length / 1GB, 2)
Write-Host "DONE:" -ForegroundColor Green
Write-Host "  Shard 1 : $shard1 ($s1 GiB)"
Write-Host "  PLE / 2 : $pleTarget ($s2 GiB)"
Write-Host "  Hardlink: $shard2Link -> $pleTarget"
