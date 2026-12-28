<#
.SYNOPSIS
    Packages RigBot into a single 100% ZERO-PYTHON self-contained `.vst3` bundle folder
    (`RigBot.vst3\Contents\Resources\...`) with native C++20 DLL backend:
      - Compiled `RigBot.vst3` native x86_64 VST3 binary + moduleinfo.json
      - Compiled `PedaLMEngine.dll` native C++20 backend (replaces ALL Python/FastAPI/Uvicorn code)
      - Compiled `PedaLMProbeWorker.exe` native C++ crash-isolated VST3 prober
      - Trimmed `llama-server.exe` + `ggml-cuda.dll` / `ggml-cpu-*.dll` + CUDA runtime DLLs
      - Model weights (zero-copy OS mmap inside Contents\Resources)
      - Static assets & calibration data
      - ZERO `.py` files and ZERO Python runtime dependencies anywhere inside `.vst3`!
#>
param(
    [string]$DistVst3   = "",
    [string]$TargetVst3 = "$env:LOCALAPPDATA\Programs\Common\VST3\RigBot.vst3",
    [switch]$SkipSystemSync,
    [switch]$IncludeWeights = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot   = (Resolve-Path "$PSScriptRoot\..\..").Path
$BuildDir   = Join-Path $RepoRoot "pedalm_vst\build"
$BuildVst3  = Join-Path $BuildDir "PedaLMRack_artefacts\Release\VST3\RigBot.vst3"
$EngineDll  = Join-Path $BuildDir "Release\PedaLMEngine.dll"
$ProbeExe   = Join-Path $BuildDir "PedaLMProbeWorker_artefacts\Release\PedaLMProbeWorker.exe"

if (-not $DistVst3) {
    $DistVst3 = Join-Path $RepoRoot "pedalm_vst\dist\RigBot.vst3"
}

foreach ($reqFile in @($BuildVst3, $EngineDll, $ProbeExe)) {
    if (-not (Test-Path $reqFile)) {
        throw "Required Release build artifact not found: $reqFile (build Release first)"
    }
}

function Copy-CleanDir([string]$Src, [string]$Dst) {
    if (-not (Test-Path $Src)) { return }
    if (Test-Path $Dst) {
        Remove-Item -Path $Dst -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $Dst -Parent) | Out-Null
    Copy-Item -Path $Src -Destination $Dst -Recurse -Force
}

function Copy-TrimmedLlamaRuntime([string]$SrcDir, [string]$DstDir) {
    if (Test-Path $DstDir) { Remove-Item -Path $DstDir -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $DstDir | Out-Null

    $KeepPatterns = @(
        "llama-server.exe",
        "llama-server-impl.dll",
        "llama-common.dll",
        "mtmd.dll",
        "llama.dll",
        "ggml.dll",
        "ggml-base.dll",
        "ggml-cuda.dll",
        "ggml-cpu-*.dll",
        "cudart64_*.dll",
        "cublas64_*.dll",
        "cublasLt64_*.dll",
        "libomp.dll",
        "LICENSE-LLVM-OpenMP"
    )
    foreach ($pat in $KeepPatterns) {
        Get-ChildItem -Path $SrcDir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination (Join-Path $DstDir $_.Name) -Force
        }
    }
}

function Populate-SingleBundle([string]$DestBundle, [bool]$AllowLockedBinaryFallback) {
    $DestBinDir = Join-Path $DestBundle "Contents\x86_64-win"
    $DestResDir = Join-Path $DestBundle "Contents\Resources"
    $ResAssets  = Join-Path $DestResDir "local_assets"
    $ResBackend = Join-Path $DestResDir "backend"

    # Clean up any accidental nested duplicate directory or legacy Python backend folder
    $NestedDup = Join-Path $DestBundle "RigBot.vst3"
    if (Test-Path $NestedDup) { Remove-Item -Path $NestedDup -Recurse -Force }
    if (Test-Path $ResBackend) { Remove-Item -Path $ResBackend -Recurse -Force }

    New-Item -ItemType Directory -Force -Path $DestBinDir, $DestResDir, $ResAssets | Out-Null

    # 1) Native x86_64 VST3 binary + moduleinfo.json + desktop.ini
    $SrcBin = Join-Path $BuildVst3 "Contents\x86_64-win\RigBot.vst3"
    $DstBin = Join-Path $DestBinDir "RigBot.vst3"
    $BinaryLocked = $false
    try {
        Copy-Item -Path $SrcBin -Destination $DstBin -Force
    } catch {
        if ($AllowLockedBinaryFallback) {
            $BinaryLocked = $true
            Write-Warning "Native binary locked by an open DAW: $DstBin -- close DAW and re-run to replace binary."
        } else {
            throw
        }
    }
    $ModInfo = Join-Path $BuildVst3 "Contents\Resources\moduleinfo.json"
    if (Test-Path $ModInfo) { Copy-Item -Path $ModInfo -Destination (Join-Path $DestResDir "moduleinfo.json") -Force }
    $DeskIni = Join-Path $BuildVst3 "desktop.ini"
    if (Test-Path $DeskIni) { Copy-Item -Path $DeskIni -Destination (Join-Path $DestBundle "desktop.ini") -Force }

    # 2) Native C++20 Engine DLL + Crash-Isolated VST3 Prober EXE (ZERO PYTHON!)
    Copy-Item -Path $EngineDll -Destination (Join-Path $DestResDir "PedaLMEngine.dll") -Force
    Copy-Item -Path $ProbeExe  -Destination (Join-Path $DestResDir "PedaLMProbeWorker.exe") -Force

    # 3) Trimmed llama.cpp CUDA/CPU runtime (server + DLLs only; zero unused CLI EXEs, zero .py)
    Copy-TrimmedLlamaRuntime (Join-Path $RepoRoot "local_assets\llama_cpp") (Join-Path $ResAssets "llama_cpp")

    # 4) Static Acoustic Data Assets (Latest Psycho-Card v3.2 built-in LV2 cards ONLY — zero NDSP prior!)
    Copy-Item -Path (Join-Path $RepoRoot "lv2_env\canonical_aliases.json") -Destination $ResAssets -Force
    $CardsDst = Join-Path $ResAssets "cards"
    if (Test-Path $CardsDst) { Remove-Item -Path $CardsDst -Recurse -Force }
    if (Test-Path (Join-Path $RepoRoot "local_assets\cards\v3_2")) {
        Copy-CleanDir (Join-Path $RepoRoot "local_assets\cards\v3_2") (Join-Path $CardsDst "v3_2")
    } else {
        Copy-CleanDir (Join-Path $RepoRoot "local_assets\cards\v3") (Join-Path $CardsDst "v3")
    }
    Copy-CleanDir (Join-Path $RepoRoot "local_assets\probe_bank_v3") (Join-Path $ResAssets "probe_bank_v3")
    $Lv2IdxSrc = Join-Path $RepoRoot "local_assets\lv2_port_index_linux.json"
    if (Test-Path $Lv2IdxSrc) { Copy-Item -Path $Lv2IdxSrc -Destination (Join-Path $ResAssets "lv2_port_index_linux.json") -Force }
    $FactoryPresetsSrc = Join-Path $RepoRoot "local_assets\factory_presets.json"
    if (Test-Path $FactoryPresetsSrc) { Copy-Item -Path $FactoryPresetsSrc -Destination (Join-Path $ResAssets "factory_presets.json") -Force }
    $OldNdspBind = Join-Path $ResAssets "ndsp_host_bindings.json"
    if (Test-Path $OldNdspBind) { Remove-Item -Path $OldNdspBind -Force }

    # 4b) Bundle matched Windows MOD Desktop LV2 plugins directly inside Contents\Resources\lv2\
    #     so RigBot works out-of-the-box on ANY Windows PC without requiring external MOD Desktop!
    $BundledLv2Dst = Join-Path $DestResDir "lv2"
    if (Test-Path $BundledLv2Dst) { Remove-Item -Path $BundledLv2Dst -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $BundledLv2Dst | Out-Null
    $SysLv2Root = Join-Path $env:APPDATA "LV2"
    $AliasJson = Get-Content -Raw -Encoding UTF8 (Join-Path $RepoRoot "lv2_env\canonical_aliases.json") | ConvertFrom-Json
    $WantedUris = New-Object 'System.Collections.Generic.HashSet[string]'
    if ($AliasJson.canonical_to_uri) {
        foreach ($prop in $AliasJson.canonical_to_uri.PSObject.Properties) {
            if ($prop.Value -is [string] -and $prop.Value.Length -gt 0) {
                [void]$WantedUris.Add($prop.Value)
            }
        }
    }
    $CopiedLv2Count = 0
    if (Test-Path $SysLv2Root) {
        foreach ($bDir in (Get-ChildItem -Path $SysLv2Root -Directory -Filter "*.lv2")) {
            $matched = $false
            foreach ($ttl in (Get-ChildItem -Path $bDir.FullName -File -Filter "*.ttl" -ErrorAction SilentlyContinue)) {
                $txt = Get-Content -Raw -Encoding UTF8 $ttl.FullName -ErrorAction SilentlyContinue
                if (-not $txt) { continue }
                foreach ($m in [regex]::Matches($txt, '<((?:https?://|urn:)[^>]+)>')) {
                    if ($WantedUris.Contains($m.Groups[1].Value)) {
                        $matched = $true
                        break
                    }
                }
                if ($matched) { break }
            }
            if ($matched) {
                Copy-Item -Path $bDir.FullName -Destination (Join-Path $BundledLv2Dst $bDir.Name) -Recurse -Force
                $CopiedLv2Count++
            }
        }
    }
    Write-Host "      Bundled $CopiedLv2Count built-in MOD LV2 plugin bundles -> $BundledLv2Dst"

    # 5) Ensure no stale kv_cache folder (KV-Cache builds dynamically in %APPDATA%\PedaLM\kv_cache)
    $KvDst = Join-Path $ResAssets "kv_cache"
    if (Test-Path $KvDst) { Remove-Item -Path $KvDst -Recurse -Force }

    # 6) Latest Q8_0 GGUF model weights (zero-copy OS mmap)
    $GgufDst = Join-Path $ResAssets "gguf"
    if ($IncludeWeights) {
        $GgufSrc = Join-Path $RepoRoot "local_assets\gguf\pedalm_psycho_v3_1_q8_0.gguf"
        if (-not (Test-Path $GgufSrc)) {
            $GgufSrc = Join-Path $RepoRoot "local_assets\gguf\pedalm_v14_2_q8_0.gguf"
        }
        if (Test-Path $GgufDst) { Remove-Item -Path $GgufDst -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $GgufDst | Out-Null
        Copy-Item -Path $GgufSrc -Destination $GgufDst -Force
    }

    # Strict Zero-Python verification gate
    $pyFiles = Get-ChildItem -Path $DestBundle -Recurse -Filter "*.py" -File -ErrorAction SilentlyContinue
    if ($pyFiles -and $pyFiles.Count -gt 0) {
        throw "ZERO-PYTHON GATE FAILED: Found $($pyFiles.Count) .py files inside $DestBundle!"
    }

    $totalBytes = (Get-ChildItem -Path $DestBundle -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $totalMb = [math]::Round($totalBytes / 1MB, 1)
    return @{ Path = $DestBundle; TotalMb = $totalMb; BinaryLocked = $BinaryLocked }
}

# Remove stale legacy "PedaLM Rack.vst3" folders so DAWs only discover RigBot.vst3
foreach ($legacy in @(
    (Join-Path $RepoRoot "pedalm_vst\dist\PedaLM Rack.vst3"),
    "$env:LOCALAPPDATA\Programs\Common\VST3\PedaLM Rack.vst3"
)) {
    if (Test-Path $legacy) {
        Write-Host "[CLEAN] Removing legacy VST3 bundle -> $legacy"
        Remove-Item -Path $legacy -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "[1/2] Packaging pristine ZERO-PYTHON release VST3 bundle -> $DistVst3"
if (Test-Path $DistVst3) { Remove-Item -Path $DistVst3 -Recurse -Force }
$rDist = Populate-SingleBundle -DestBundle $DistVst3 -AllowLockedBinaryFallback $false
Write-Host "      OK: $($rDist.Path) ($($rDist.TotalMb) MB | 0 .py files)"

if (-not $SkipSystemSync -and $TargetVst3) {
    Write-Host "[2/2] Syncing ZERO-PYTHON VST3 bundle into system VST3 folder -> $TargetVst3"
    $rSys = Populate-SingleBundle -DestBundle $TargetVst3 -AllowLockedBinaryFallback $true
    Write-Host "[DONE] Packaged ZERO-PYTHON VST3 bundle: $($rSys.Path) ($($rSys.TotalMb) MB | BinaryLocked=$($rSys.BinaryLocked) | 0 .py files)"
} else {
    Write-Host "[DONE] Packaged ZERO-PYTHON VST3 bundle (system sync skipped): $($rDist.Path) ($($rDist.TotalMb) MB | 0 .py files)"
}
