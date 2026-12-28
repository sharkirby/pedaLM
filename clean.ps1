<#
.SYNOPSIS
    RigBot / PedaLM Lifecycle Clean Script.
    Safely cleans build outputs, temporary caches, and optionally dist/release artifacts.
    NEVER deletes source code, Git history, local_assets weights, or JUCE sources.

.EXAMPLE
    .\clean.ps1                  # Clean CMake build/ + __pycache__ + temp files
    .\clean.ps1 -Dist            # Also clean pedalm_vst\dist\
    .\clean.ps1 -Release         # Also clean release\
    .\clean.ps1 -All             # Clean build/, dist/, release/, and caches
    .\clean.ps1 -StopProcesses   # Stop running RigBot / llama-server before cleaning
#>
param(
    [switch]$Dist,
    [switch]$Release,
    [switch]$All,
    [switch]$StopProcesses
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot

if ($All) {
    $Dist = $true
    $Release = $true
}

if ($StopProcesses) {
    foreach ($procName in @("RigBot", "llama-server", "PedaLMProbeWorker", "PedaLMSelfTest")) {
        $procs = Get-Process -Name $procName -ErrorAction SilentlyContinue
        if ($procs) {
            Write-Host "[CLEAN] Stopping running process: $procName ($($procs.Count))"
            $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Milliseconds 400
}

function Remove-DirSafe([string]$Path, [string]$Label) {
    if (Test-Path $Path) {
        Write-Host "[CLEAN] Removing $Label -> $Path"
        Remove-Item -Path $Path -Recurse -Force
    } else {
        Write-Host "[CLEAN] Already clean: $Label"
    }
}

# 1) CMake build directory
Remove-DirSafe (Join-Path $RepoRoot "pedalm_vst\build") "CMake build directory"

# 2) Python __pycache__ & pytest caches inside pedalm_vst
$caches = Get-ChildItem -Path (Join-Path $RepoRoot "pedalm_vst") -Directory -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -in @("__pycache__", ".pytest_cache") }
foreach ($c in $caches) {
    Remove-Item -Path $c.FullName -Recurse -Force -ErrorAction SilentlyContinue
}

# 3) Legacy "PedaLM Rack.vst3" remnants
foreach ($legacy in @(
    (Join-Path $RepoRoot "pedalm_vst\dist\PedaLM Rack.vst3"),
    "$env:LOCALAPPDATA\Programs\Common\VST3\PedaLM Rack.vst3"
)) {
    if (Test-Path $legacy) {
        Remove-DirSafe $legacy "Legacy PedaLM Rack.vst3"
    }
}

# 4) Optional dist/ and release/
if ($Dist) {
    Remove-DirSafe (Join-Path $RepoRoot "pedalm_vst\dist") "Staging dist/ folder"
}
if ($Release) {
    Remove-DirSafe (Join-Path $RepoRoot "release") "Release output folder"
}

Write-Host "[CLEAN] Done."
