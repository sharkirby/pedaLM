<#
.SYNOPSIS
    Ensures JUCE 8.0.15 is present under `pedalm_vst/third_party/JUCE` and that the
    RigBot Windows/Cubase/ASIO patch (`pedalm_vst/patches/juce-8.0.15-rigbot.patch`)
    is cleanly applied. Idempotent and safe to run on every build.
#>
param(
    [switch]$ForceReapply
)

$ErrorActionPreference = "Stop"
$RepoRoot  = (Resolve-Path "$PSScriptRoot\..\..").Path
$JuceDir   = Join-Path $RepoRoot "pedalm_vst\third_party\JUCE"
$PatchFile = Join-Path $RepoRoot "pedalm_vst\patches\juce-8.0.15-rigbot.patch"

if (-not (Test-Path (Join-Path $JuceDir "CMakeLists.txt"))) {
    Write-Host "[JUCE] Cloning JUCE 8.0.15 (shallow) into $JuceDir ..."
    New-Item -ItemType Directory -Force -Path (Split-Path $JuceDir -Parent) | Out-Null
    git clone --depth 1 --branch 8.0.15 https://github.com/juce-framework/JUCE.git $JuceDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone JUCE 8.0.15" }
}

if (Test-Path $PatchFile) {
    $markerFile = Join-Path $JuceDir "modules\juce_audio_plugin_client\Standalone\juce_StandaloneFilterWindow.h"
    $alreadyApplied = (Test-Path $markerFile) -and (Select-String -Path $markerFile -Pattern "customAudioSettingsDialogHook" -Quiet)

    if ($ForceReapply) {
        Write-Host "[JUCE] Resetting JUCE working tree and re-applying RigBot patch..."
        git -C $JuceDir checkout -- .
        git -C $JuceDir apply --whitespace=nowarn $PatchFile
        if ($LASTEXITCODE -ne 0) { throw "Failed to apply JUCE patch: $PatchFile" }
    } elseif (-not $alreadyApplied) {
        Write-Host "[JUCE] Applying RigBot JUCE patch -> $PatchFile"
        git -C $JuceDir apply --whitespace=nowarn $PatchFile
        if ($LASTEXITCODE -ne 0) { throw "Failed to apply JUCE patch: $PatchFile" }
    } else {
        Write-Host "[JUCE] JUCE 8.0.15 + RigBot patch verified."
    }
}
