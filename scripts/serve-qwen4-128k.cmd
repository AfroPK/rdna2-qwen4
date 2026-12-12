@echo off
REM Standalone launcher for Qwen4-35B-A3B (128K) on AMD RDNA2 via RustingStrata Vulkan.
REM Pass any serve-qwen4-128k.ps1 flags, e.g.:
REM   serve-qwen4-128k.cmd -Profile strict-lossless -Port 8080
REM   serve-qwen4-128k.cmd -Profile max-decode
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve-qwen4-128k.ps1" %*
