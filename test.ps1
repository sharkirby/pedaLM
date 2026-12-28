<#
.SYNOPSIS
    RigBot Automated Verification Runner (Lifecycle Test Stage).

.EXAMPLE
    .\test.ps1             # Quick gate: C++ PedaLMSelfTest (7 E2E) + T02 + T11
    .\test.ps1 -Full       # Full suite: PedaLMSelfTest + T01..T11
    .\test.ps1 -WithUI     # Full suite including live GUI interaction checks
    .\test.ps1 -Only T02,T11
#>
param(
    [switch]$Full,
    [switch]$WithUI,
    [string]$Only = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot    = $PSScriptRoot
$SelfTestExe = Join-Path $RepoRoot "pedalm_vst\build\PedaLMSelfTest_artefacts\Release\PedaLMSelfTest.exe"
$SuitePy     = Join-Path $RepoRoot "pedalm_vst\tests\run_full_test_suite.py"

if (-not (Test-Path $SelfTestExe)) {
    throw "PedaLMSelfTest.exe not found: $SelfTestExe (run .\build.ps1 first)"
}

if (-not $Only) {
    Write-Host "=== [TEST 1/2] Native C++20 E2E Self-Test (PedaLMSelfTest.exe) ==="
    & $SelfTestExe
    if ($LASTEXITCODE -ne 0) { throw "PedaLMSelfTest.exe failed with exit code $LASTEXITCODE" }
}

Write-Host "=== [TEST 2/2] Automated Release Test Suite (run_full_test_suite.py) ==="
$pyArgs = @($SuitePy)
if ($Only) {
    $pyArgs += @("--only", $Only)
} elseif ($Full -or $WithUI) {
    if ($WithUI) { $pyArgs += "--with-ui" }
} else {
    $pyArgs += @("--only", "T02,T11")
}

& python @pyArgs
if ($LASTEXITCODE -ne 0) { throw "Automated test suite failed with exit code $LASTEXITCODE" }

# Verify zero orphan background processes
$orphans = Get-Process -Name "RigBot", "llama-server", "PedaLMProbeWorker" -ErrorAction SilentlyContinue
if ($orphans) {
    Write-Warning "Detected orphan processes after tests: $($orphans.Name -join ', ')"
} else {
    Write-Host "[TEST] All verification gates passed (0 orphan processes)."
}
