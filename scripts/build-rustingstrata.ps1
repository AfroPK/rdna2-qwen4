<#
.SYNOPSIS
  Clones RustingStrata, applies the WDDM Vulkan VRAM headroom patch, and builds a native release binary.

.PARAMETER InstallDir
  Target directory for the RustingStrata checkout and release build. Default: C:\Tools\rustingstrata-main

.PARAMETER Commit
  Verified commit SHA tested on RX 6750 XT (includes PR #372 Vulkan STRATA_KV_HOST=all + PR #364/#366/#370).
  Pass -Latest to build origin/main instead.

.EXAMPLE
  .\scripts\build-rustingstrata.ps1
  .\scripts\build-rustingstrata.ps1 -InstallDir C:\Tools\rustingstrata-main -Latest
#>
[CmdletBinding()]
param(
  [string]$InstallDir = "C:\Tools\rustingstrata-main",
  [string]$Commit = "ca1ec6f62bf5f8623d67531ed8e1d572570932ba",
  [switch]$Latest
)

$ErrorActionPreference = "Stop"

foreach ($tool in @("git", "cargo", "rustc")) {
  if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
    throw "Required tool '$tool' not found in PATH."
  }
}

$repoRoot  = Split-Path -Parent $PSScriptRoot
$patchFile = Join-Path $repoRoot "patches\rustingstrata-wddm-vram-headroom.patch"
if (-not (Test-Path $patchFile)) { throw "Patch not found: $patchFile" }

if (-not (Test-Path $InstallDir)) {
  Write-Host "[1/4] Cloning RustingStudio/RustingStrata into $InstallDir..." -ForegroundColor Cyan
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $InstallDir) | Out-Null
  & git clone https://github.com/RustingStudio/RustingStrata.git $InstallDir
  if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
} else {
  Write-Host "[1/4] Fetching updates in existing repo $InstallDir..." -ForegroundColor Cyan
  & git -C $InstallDir fetch origin
  if ($LASTEXITCODE -ne 0) { throw "git fetch failed" }
}

Push-Location $InstallDir
try {
  if ($Latest) {
    Write-Host "[2/4] Checking out latest origin/main..." -ForegroundColor Cyan
    & git checkout --detach origin/main
  } else {
    Write-Host "[2/4] Checking out verified commit $Commit..." -ForegroundColor Cyan
    & git checkout --detach $Commit
  }
  if ($LASTEXITCODE -ne 0) { throw "git checkout failed" }

  Write-Host "[3/4] Applying WDDM Vulkan lazy-scratch headroom patch..." -ForegroundColor Cyan
  & git apply --check $patchFile 2>$null
  if ($LASTEXITCODE -eq 0) {
    & git apply $patchFile
    if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
    Write-Host "  Applied patches/rustingstrata-wddm-vram-headroom.patch" -ForegroundColor Green
  } else {
    & git apply --reverse --check $patchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
      Write-Host "  Patch already applied; continuing." -ForegroundColor Yellow
    } else {
      throw "Patch does not apply cleanly on this commit. Inspect src/gpu_model.rs around ExpertCache::new."
    }
  }

  Write-Host "[4/4] Building native release binary (RUSTFLAGS='-C target-cpu=native')..." -ForegroundColor Cyan
  $env:RUSTFLAGS = "-C target-cpu=native"
  & cargo build --release
  if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }

  $bin = Join-Path $InstallDir "target\release\rustingstrata.exe"
  if (-not (Test-Path $bin)) { throw "Expected binary missing: $bin" }

  Write-Host "`nBuild succeeded:" -ForegroundColor Green
  Write-Host "  Binary: $bin"
  & $bin --version
} finally {
  Pop-Location
}
