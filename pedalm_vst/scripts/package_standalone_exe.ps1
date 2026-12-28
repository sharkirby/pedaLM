<#
.SYNOPSIS
    Packages RigBot Standalone (`RigBot.exe`) into a 100% ZERO-PYTHON, self-contained,
    portable Windows desktop application folder (`pedalm_vst\dist\RigBot_Standalone\`):
      - `RigBot.exe` (native x86_64 JUCE Standalone application)
      - `Resources\PedaLMEngine.dll` (native C++20 zero-Python inference & orchestration engine)
      - `Resources\PedaLMProbeWorker.exe` (crash-isolated native C++ VST3 prober)
      - `Resources\lv2\*.lv2` (85 bundled built-in MOD LV2 audio effect bundles)
      - `Resources\local_assets\` (trimmed llama.cpp CUDA/CPU runtime, latest Q8_0 GGUF weights,
        Psycho-Card v3.2 built-in LV2 cards, 25 Astra 6.3-verified factory presets, calibration data)
      - ZERO `.py` files, ZERO Python dependency, ZERO NDSP/third-party prior!
#>
param(
    [string]$DistDir = "",
    [string]$Vst3ResourcesDir = "",
    [switch]$IncludeWeights = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot      = (Resolve-Path "$PSScriptRoot\..\..").Path
$BuildDir      = Join-Path $RepoRoot "pedalm_vst\build"
$StandaloneExe = Join-Path $BuildDir "PedaLMRack_artefacts\Release\Standalone\RigBot.exe"
$EngineDll     = Join-Path $BuildDir "Release\PedaLMEngine.dll"
$ProbeExe      = Join-Path $BuildDir "PedaLMProbeWorker_artefacts\Release\PedaLMProbeWorker.exe"
$DistVst3Res   = if ($Vst3ResourcesDir) { $Vst3ResourcesDir } else { Join-Path $RepoRoot "pedalm_vst\dist\RigBot.vst3\Contents\Resources" }

if (-not $DistDir) {
    $DistDir = Join-Path $RepoRoot "pedalm_vst\dist\RigBot_Standalone"
}

foreach ($reqFile in @($StandaloneExe, $EngineDll, $ProbeExe)) {
    if (-not (Test-Path $reqFile)) {
        throw "Required Release build artifact not found: $reqFile (build Release first)"
    }
}

function Copy-CleanDir([string]$Src, [string]$Dst) {
    if (-not (Test-Path $Src)) { return }
    if (Test-Path $Dst) { Remove-Item -Path $Dst -Recurse -Force }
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

Write-Host "[1/3] Preparing pristine ZERO-PYTHON Standalone folder -> $DistDir"
if (Test-Path $DistDir) {
    Remove-Item -Path $DistDir -Recurse -Force
}
$ResDir    = Join-Path $DistDir "Resources"
$ResAssets = Join-Path $ResDir "local_assets"
New-Item -ItemType Directory -Force -Path $DistDir, $ResDir, $ResAssets | Out-Null

# 1) Standalone Executable + Native C++20 Engine DLL + Crash-Isolated VST3 Prober
Copy-Item -Path $StandaloneExe -Destination (Join-Path $DistDir "RigBot.exe") -Force
Copy-Item -Path $EngineDll     -Destination (Join-Path $ResDir "PedaLMEngine.dll") -Force
Copy-Item -Path $ProbeExe      -Destination (Join-Path $ResDir "PedaLMProbeWorker.exe") -Force

# 2) Trimmed llama.cpp CUDA/CPU runtime
Copy-TrimmedLlamaRuntime (Join-Path $RepoRoot "local_assets\llama_cpp") (Join-Path $ResAssets "llama_cpp")

# 3) Static Acoustic Data Assets (Psycho-Card v3.2 built-in LV2 cards + 25 Astra factory presets — zero NDSP prior!)
Copy-Item -Path (Join-Path $RepoRoot "lv2_env\canonical_aliases.json") -Destination $ResAssets -Force
if (Test-Path (Join-Path $RepoRoot "local_assets\cards\v3_2")) {
    Copy-CleanDir (Join-Path $RepoRoot "local_assets\cards\v3_2") (Join-Path $ResAssets "cards\v3_2")
} else {
    Copy-CleanDir (Join-Path $RepoRoot "local_assets\cards\v3") (Join-Path $ResAssets "cards\v3")
}
Copy-CleanDir (Join-Path $RepoRoot "local_assets\probe_bank_v3") (Join-Path $ResAssets "probe_bank_v3")
$Lv2IdxSrc = Join-Path $RepoRoot "local_assets\lv2_port_index_linux.json"
if (Test-Path $Lv2IdxSrc) { Copy-Item -Path $Lv2IdxSrc -Destination (Join-Path $ResAssets "lv2_port_index_linux.json") -Force }
$FactoryPresetsSrc = Join-Path $RepoRoot "local_assets\factory_presets.json"
if (Test-Path $FactoryPresetsSrc) { Copy-Item -Path $FactoryPresetsSrc -Destination (Join-Path $ResAssets "factory_presets.json") -Force }

# 4) Bundle all 85 built-in MOD LV2 plugins directly inside Resources\lv2\
$BundledLv2Dst = Join-Path $ResDir "lv2"
$Vst3Lv2Src = Join-Path $DistVst3Res "lv2"
if (Test-Path $Vst3Lv2Src) {
    Copy-CleanDir $Vst3Lv2Src $BundledLv2Dst
    $CopiedLv2Count = (Get-ChildItem -Path $BundledLv2Dst -Directory -Filter "*.lv2").Count
} else {
    New-Item -ItemType Directory -Force -Path $BundledLv2Dst | Out-Null
    $SysLv2Root = Join-Path $env:APPDATA "LV2"
    $AliasJson = Get-Content -Raw -Encoding UTF8 (Join-Path $RepoRoot "lv2_env\canonical_aliases.json") | ConvertFrom-Json
    $WantedUris = New-Object 'System.Collections.Generic.HashSet[string]'
    if ($AliasJson.canonical_to_uri) {
        foreach ($prop in $AliasJson.canonical_to_uri.PSObject.Properties) {
            if ($prop.Value -is [string] -and $prop.Value.Length -gt 0) { [void]$WantedUris.Add($prop.Value) }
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
                    if ($WantedUris.Contains($m.Groups[1].Value)) { $matched = $true; break }
                }
                if ($matched) { break }
            }
            if ($matched) {
                Copy-Item -Path $bDir.FullName -Destination (Join-Path $BundledLv2Dst $bDir.Name) -Recurse -Force
                $CopiedLv2Count++
            }
        }
    }
}
Write-Host "[2/3] Bundled $CopiedLv2Count built-in MOD LV2 plugin bundles -> $BundledLv2Dst"

# 5) Latest Q8_0 GGUF model weights
if ($IncludeWeights) {
    $GgufSrc = Join-Path $RepoRoot "local_assets\gguf\pedalm_psycho_v3_1_q8_0.gguf"
    if (-not (Test-Path $GgufSrc)) {
        $GgufSrc = Join-Path $RepoRoot "local_assets\gguf\pedalm_v14_2_q8_0.gguf"
    }
    $GgufDst = Join-Path $ResAssets "gguf"
    New-Item -ItemType Directory -Force -Path $GgufDst | Out-Null
    Copy-Item -Path $GgufSrc -Destination $GgufDst -Force
}

# 6) Strict Zero-Python & Zero-NDSP-Prior verification gate
$pyFiles = Get-ChildItem -Path $DistDir -Recurse -Filter "*.py" -File -ErrorAction SilentlyContinue
if ($pyFiles -and $pyFiles.Count -gt 0) {
    throw "ZERO-PYTHON GATE FAILED: Found $($pyFiles.Count) .py files inside $DistDir!"
}
foreach ($forb in @(
    (Join-Path $ResAssets "ndsp_host_bindings.json"),
    (Join-Path $ResAssets "cards\ndsp113"),
    (Join-Path $ResAssets "cards\ndsp113_v3")
)) {
    if (Test-Path $forb) { throw "ZERO-NDSP-PRIOR GATE FAILED: Found $forb!" }
}

$totalBytes = (Get-ChildItem -Path $DistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$totalMb = [math]::Round($totalBytes / 1MB, 1)
Write-Host "[3/3] DONE! Packaged self-contained ZERO-PYTHON Standalone app -> $(Join-Path $DistDir 'RigBot.exe') ($totalMb MB | $CopiedLv2Count LV2s | 0 .py files)"
