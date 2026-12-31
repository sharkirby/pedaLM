<#
.SYNOPSIS
    RigBot Unified Lifecycle Build, Test & Release Packager.
    On every iteration, builds Release targets and publishes ALL 3 artifacts into `release\v<VERSION>\`:
      1. `RigBot.vst3\`                         — Portable zero-Python VST3 bundle (also synced to system VST3)
      2. `RigBot_Standalone\RigBot.exe`         — Portable zero-Python Standalone ASIO/WASAPI desktop app
      3. `RigBot-v<VERSION>-Windows-x64-Setup.exe` — Windows GUI Installer (VST3 + Standalone, shared Resources)
      4. `release_manifest.json` & `SHA256SUMS.txt`

.EXAMPLE
    .\build.ps1                                 # Incremental build + package VST3, Standalone & Setup.exe
    .\build.ps1 -Clean -Test                    # Full clean rebuild + automated tests + full release package
    .\build.ps1 -SkipInstaller                  # Fast dev loop: build + portable VST3 & Standalone only
    .\build.ps1 -BumpVersion patch -Test        # Bump VERSION (e.g. 1.0.0 -> 1.0.1), build, test & release
    .\build.ps1 -SetVersion 1.2.0 -Clean -Test  # Set exact VERSION and produce clean release
#>
param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [int]$Jobs = 8,
    [switch]$Clean,
    [switch]$Test,
    [switch]$FullTest,
    [switch]$SkipInstaller,
    [switch]$NoSyncSystemVst3,
    [switch]$KeepOldReleases,
    [ValidateSet("", "alpha", "patch", "minor", "major")]
    [string]$BumpVersion = "",
    [string]$SetVersion = ""
)

$ErrorActionPreference = "Stop"
$swTotal = [System.Diagnostics.Stopwatch]::StartNew()
$RepoRoot    = $PSScriptRoot
$VersionFile = Join-Path $RepoRoot "VERSION"
$VstRoot     = Join-Path $RepoRoot "pedalm_vst"
$BuildDir    = Join-Path $VstRoot "build"
$DistDir     = Join-Path $VstRoot "dist"

# ---------------------------------------------------------------------------
# Helper: Locate CMake & Inno Setup 6
# ---------------------------------------------------------------------------
function Find-CMake {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files\CMake\bin\cmake.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    throw "CMake not found. Install Visual Studio 2022 C++ CMake tools or CMake."
}

function Find-ISCC {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    return $null
}

function Copy-MirrorDir([string]$Src, [string]$Dst) {
    if (Test-Path $Dst) { Remove-Item -Path $Dst -Recurse -Force }
    New-Item -ItemType Directory -Force -Path (Split-Path $Dst -Parent) | Out-Null
    Copy-Item -Path $Src -Destination $Dst -Recurse -Force
}

# ---------------------------------------------------------------------------
# 0) Semantic Version Management (VERSION file, supports pre-release e.g. 0.1.0-alpha.1)
# ---------------------------------------------------------------------------
if (-not (Test-Path $VersionFile)) {
    Set-Content -Path $VersionFile -Value "0.1.0-alpha.1" -Encoding ASCII
}
$Version = (Get-Content -Raw $VersionFile).Trim()
if ($SetVersion) {
    if ($SetVersion -notmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$') {
        throw "Invalid semantic version '$SetVersion' (expected e.g. 0.1.0-alpha.1 or 0.1.0)"
    }
    $Version = $SetVersion
    Set-Content -Path $VersionFile -Value $Version -Encoding ASCII
    Write-Host "[VERSION] Set VERSION -> $Version"
} elseif ($BumpVersion) {
    $coreVer = ($Version -replace '-.*$', '')
    $parts = $coreVer.Split('.') | ForEach-Object { [int]$_ }
    switch ($BumpVersion) {
        "alpha" {
            if ($Version -match '^(\d+\.\d+\.\d+)-alpha\.(\d+)$') {
                $Version = "$($Matches[1])-alpha.$([int]$Matches[2] + 1)"
            } else {
                $Version = "$coreVer-alpha.1"
            }
        }
        "major" { $parts[0]++; $parts[1] = 0; $parts[2] = 0; $Version = "$($parts[0]).$($parts[1]).$($parts[2])" }
        "minor" { $parts[1]++; $parts[2] = 0; $Version = "$($parts[0]).$($parts[1]).$($parts[2])" }
        "patch" { $parts[2]++; $Version = "$($parts[0]).$($parts[1]).$($parts[2])" }
    }
    Set-Content -Path $VersionFile -Value $Version -Encoding ASCII
    Write-Host "[VERSION] Bumped ($BumpVersion) -> $Version"
}
$NumericVersion = (($Version -replace '-.*$', '') + ".0")

$GitCommit = (git -C $RepoRoot rev-parse --short HEAD 2>$null)
if (-not $GitCommit) { $GitCommit = "uncommitted" }
$GitBranch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD 2>$null)
if (-not $GitBranch) { $GitBranch = "unknown" }

Write-Host "================================================================="
Write-Host " RigBot Lifecycle Build & Release | v$Version ($Config | $GitBranch@$GitCommit)"
Write-Host "================================================================="

# ---------------------------------------------------------------------------
# 1) Optional Clean
# ---------------------------------------------------------------------------
if ($Clean) {
    Write-Host "[STEP 1/6] Running clean.ps1..."
    & (Join-Path $RepoRoot "clean.ps1") -StopProcesses
} else {
    Write-Host "[STEP 1/6] Incremental build (pass -Clean for full rebuild)."
}

# ---------------------------------------------------------------------------
# 2) Ensure JUCE 8.0.15 + RigBot Patch
# ---------------------------------------------------------------------------
Write-Host "[STEP 2/6] Verifying JUCE 8.0.15 + RigBot patches..."
& (Join-Path $VstRoot "scripts\ensure_juce.ps1")

# ---------------------------------------------------------------------------
# 3) Configure & Build C++20 Native Targets
# ---------------------------------------------------------------------------
$CMake = Find-CMake
Write-Host "[STEP 3/6] Configuring & building C++20 targets ($Config, -j$Jobs)..."
if (-not (Test-Path (Join-Path $BuildDir "CMakeCache.txt"))) {
    & $CMake -S $VstRoot -B $BuildDir -G "Visual Studio 17 2022" -A x64
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }
} else {
    # Re-run fast configure so VERSION changes propagate into CMakeLists.txt
    & $CMake -S $VstRoot -B $BuildDir
    if ($LASTEXITCODE -ne 0) { throw "CMake reconfigure failed ($LASTEXITCODE)" }
}

$Targets = @("PedaLMEngine", "PedaLMProbeWorker", "PedaLMEarWorker", "PedaLMRack_VST3", "PedaLMRack_Standalone", "PedaLMSelfTest")
& $CMake --build $BuildDir --config $Config --target @Targets --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }

# ---------------------------------------------------------------------------
# 4) Stage Portable VST3 & Standalone Bundles DIRECTLY into release\v<VERSION>\
#    (Eliminates redundant 4.5 GB duplicate copy in pedalm_vst\dist\!)
# ---------------------------------------------------------------------------
$ReleaseRoot = Join-Path $RepoRoot "release"
$ReleaseDir  = Join-Path $ReleaseRoot "v$Version"
if (Test-Path $DistDir) {
    Write-Host "[DISK] Removing redundant staging folder -> $DistDir"
    Remove-Item -Path $DistDir -Recurse -Force
}
if (-not $KeepOldReleases -and (Test-Path $ReleaseRoot)) {
    Get-ChildItem -Path $ReleaseRoot -Directory | Where-Object { $_.FullName -ne $ReleaseDir } | ForEach-Object {
        Write-Host "[DISK] Pruning previous release folder -> $($_.FullName) (pass -KeepOldReleases to retain)"
        Remove-Item -Path $_.FullName -Recurse -Force
    }
}
if (Test-Path $ReleaseDir) { Remove-Item -Path $ReleaseDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

$RelVst3       = Join-Path $ReleaseDir "RigBot.vst3"
$RelStandalone = Join-Path $ReleaseDir "RigBot_Standalone"

Write-Host "[STEP 4/6] Packaging portable ZERO-PYTHON VST3 & Standalone directly into $ReleaseDir ..."
if ($NoSyncSystemVst3) {
    & (Join-Path $VstRoot "scripts\package_self_contained_vst3.ps1") -DistVst3 $RelVst3 -SkipSystemSync
} else {
    & (Join-Path $VstRoot "scripts\package_self_contained_vst3.ps1") -DistVst3 $RelVst3
}
if ($LASTEXITCODE -ne 0) { throw "VST3 packaging failed ($LASTEXITCODE)" }

& (Join-Path $VstRoot "scripts\package_standalone_exe.ps1") -DistDir $RelStandalone -Vst3ResourcesDir (Join-Path $RelVst3 "Contents\Resources")
if ($LASTEXITCODE -ne 0) { throw "Standalone packaging failed ($LASTEXITCODE)" }

# ---------------------------------------------------------------------------
# 5) Optional Automated Test Gate
# ---------------------------------------------------------------------------
if ($Test -or $FullTest) {
    Write-Host "[STEP 5/6] Running automated test gate..."
    if ($FullTest) {
        & (Join-Path $RepoRoot "test.ps1") -Full
    } else {
        & (Join-Path $RepoRoot "test.ps1")
    }
    if ($LASTEXITCODE -ne 0) { throw "Test gate failed ($LASTEXITCODE)" }
} else {
    Write-Host "[STEP 5/6] Test gate skipped (pass -Test or -FullTest to run verification)."
}

# ---------------------------------------------------------------------------
# 6) Compile Windows Installer (Setup.exe) & Generate Release Manifest/Hashes
# ---------------------------------------------------------------------------
Write-Host "[STEP 6/6] Finalizing release artifacts -> $ReleaseDir"

$SetupExe = Join-Path $ReleaseDir "RigBot-v$Version-Windows-x64-Setup.exe"
$InstallerBuilt = $false
$CatalogPath = Join-Path $VstRoot "catalog\gear_catalog.json"
$CatalogObj = Get-Content -Raw -Encoding UTF8 $CatalogPath | ConvertFrom-Json

if (-not $SkipInstaller) {
    $ISCC = Find-ISCC
    if (-not $ISCC) {
        throw "Inno Setup 6 (ISCC.exe) not found! Install via: winget install --id JRSoftware.InnoSetup -e"
    }

    # Stage Curated (35 bundles) & Extra (+36 bundles = 71 bundles / 79 Windows LV2 effects) for Inno Setup
    $Lv2PacksStage = Join-Path $ReleaseDir "_lv2_packs_stage"
    $CurStage = Join-Path $Lv2PacksStage "curated"
    $ExtStage = Join-Path $Lv2PacksStage "extra"
    if (Test-Path $Lv2PacksStage) { Remove-Item -Path $Lv2PacksStage -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $CurStage, $ExtStage | Out-Null

    $Lv2SrcRoots = @(
        (Join-Path $RepoRoot "local_assets\extra_lv2_win64"),
        (Join-Path $env:APPDATA "LV2"),
        (Join-Path $RelStandalone "Resources\lv2_seed"),
        (Join-Path $env:APPDATA "PedaLM\lv2")
    )
    try {
        foreach ($bName in $CatalogObj.curated_bundles) {
            $found = $null
            foreach ($r in $Lv2SrcRoots) { $c = Join-Path $r $bName; if (Test-Path $c) { $found = $c; break } }
            if (-not $found) { throw "Missing Curated LV2 bundle '$bName' for Setup.exe" }
            Copy-Item -Path $found -Destination (Join-Path $CurStage $bName) -Recurse -Force
        }
        foreach ($bName in $CatalogObj.extra_bundles) {
            $found = $null
            foreach ($r in $Lv2SrcRoots) { $c = Join-Path $r $bName; if (Test-Path $c) { $found = $c; break } }
            if (-not $found) { throw "Missing Extended MOD LV2 bundle '$bName' for Setup.exe" }
            Copy-Item -Path $found -Destination (Join-Path $ExtStage $bName) -Recurse -Force
        }
        Set-Content -Path (Join-Path $Lv2PacksStage "curated_bundles.txt") -Value ($CatalogObj.curated_bundles -join "`r`n") -Encoding ASCII
        Set-Content -Path (Join-Path $Lv2PacksStage "full_bundles.txt")    -Value ($CatalogObj.full_bundles -join "`r`n")    -Encoding ASCII

        $IssFile = Join-Path $VstRoot "installer\RigBot.iss"
        Write-Host "      Compiling Windows Installer    -> $SetupExe (Curated=$($CatalogObj.curated_count) | Full=$($CatalogObj.full_windows_count))"
        & $ISCC "/DMyAppVersion=$Version" "/DMyAppNumericVersion=$NumericVersion" "/DStageDir=$ReleaseDir" "/DLv2PacksDir=$Lv2PacksStage" "/DOutputDir=$ReleaseDir" "/DRepoRoot=$RepoRoot" $IssFile
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed ($LASTEXITCODE)" }
        if (-not (Test-Path $SetupExe)) { throw "Expected installer not produced: $SetupExe" }
        $InstallerBuilt = $true
    } finally {
        if (Test-Path $Lv2PacksStage) { Remove-Item -Path $Lv2PacksStage -Recurse -Force }
    }
} else {
    Write-Host "      Skipping Windows Installer (-SkipInstaller set)."
}

# Compute SHA-256 checksums & release manifest
$CheckFiles = @(
    @{ Name = "RigBot.vst3/Contents/x86_64-win/RigBot.vst3"; Path = (Join-Path $RelVst3 "Contents\x86_64-win\RigBot.vst3") },
    @{ Name = "RigBot.vst3/Contents/Resources/PedaLMEngine.dll"; Path = (Join-Path $RelVst3 "Contents\Resources\PedaLMEngine.dll") },
    @{ Name = "RigBot.vst3/Contents/Resources/PedaLMEarWorker.exe"; Path = (Join-Path $RelVst3 "Contents\Resources\PedaLMEarWorker.exe") },
    @{ Name = "RigBot_Standalone/RigBot.exe"; Path = (Join-Path $RelStandalone "RigBot.exe") }
)
if ($InstallerBuilt) {
    $CheckFiles += @{ Name = (Split-Path $SetupExe -Leaf); Path = $SetupExe }
}

$ShaLines = @()
$ManifestArtifacts = @{}
foreach ($cf in $CheckFiles) {
    if (Test-Path $cf.Path) {
        $h = (Get-FileHash -Path $cf.Path -Algorithm SHA256).Hash.ToLowerInvariant()
        $sz = (Get-Item $cf.Path).Length
        $ShaLines += "$h  $($cf.Name)"
        $ManifestArtifacts[$cf.Name] = @{
            sha256 = $h
            bytes  = $sz
            mb     = [math]::Round($sz / 1MB, 2)
        }
    }
}
Set-Content -Path (Join-Path $ReleaseDir "SHA256SUMS.txt") -Value ($ShaLines -join "`r`n") -Encoding UTF8

$Vst3SizeMb       = [math]::Round(((Get-ChildItem $RelVst3 -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB, 1)
$StandaloneSizeMb = [math]::Round(((Get-ChildItem $RelStandalone -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB, 1)
$SetupSizeMb      = if ($InstallerBuilt) { [math]::Round((Get-Item $SetupExe).Length / 1MB, 1) } else { 0.0 }
$SeedLv2Count     = (Get-ChildItem (Join-Path $RelStandalone "Resources\lv2_seed") -Directory -Filter "*.lv2" -ErrorAction SilentlyContinue).Count

$Manifest = [ordered]@{
    product                   = "RigBot"
    version                   = $Version
    config                    = $Config
    git_branch                = $GitBranch
    git_commit                = $GitCommit
    built_utc                 = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    zero_python               = $true
    lv2_architecture          = "pluggable_user_appdata"
    portable_curated_seed_lv2 = $SeedLv2Count
    installer_curated_gears   = [int]$CatalogObj.curated_count
    installer_full_gears      = [int]$CatalogObj.full_windows_count
    tests_executed            = [bool]($Test -or $FullTest)
    outputs        = [ordered]@{
        vst3_bundle      = @{ path = "RigBot.vst3"; size_mb = $Vst3SizeMb }
        standalone_app   = @{ path = "RigBot_Standalone/RigBot.exe"; size_mb = $StandaloneSizeMb }
        windows_installer = @{ built = $InstallerBuilt; path = (Split-Path $SetupExe -Leaf); size_mb = $SetupSizeMb }
    }
    checksums      = $ManifestArtifacts
}
$Manifest | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $ReleaseDir "release_manifest.json") -Encoding UTF8

$swTotal.Stop()
Write-Host "================================================================="
Write-Host " RELEASE COMPLETE: RigBot v$Version (elapsed $([math]::Round($swTotal.Elapsed.TotalSeconds, 1))s)"
Write-Host "   [1] Portable VST3       : $RelVst3 ($Vst3SizeMb MB)"
Write-Host "   [2] Portable Standalone : $(Join-Path $RelStandalone 'RigBot.exe') ($StandaloneSizeMb MB)"
if ($InstallerBuilt) {
    Write-Host "   [3] Windows Installer   : $SetupExe ($SetupSizeMb MB)"
}
Write-Host "   [4] Manifest & Hashes   : $(Join-Path $ReleaseDir 'release_manifest.json')"
Write-Host "================================================================="
