<#
.SYNOPSIS
    Start the PedaLM-Ear Tone Match inference server on nitze_684 (port 8778)
    and open a local SSH port-forward (`http://127.0.0.1:8778`) for RigBot.
.EXAMPLE
    .\scripts\start_ear_match_bridge.ps1                       # Auto-start on GPU 0 (or reuse if running) + tunnel
    .\scripts\start_ear_match_bridge.ps1 -RemoteDevice cpu     # Run on CPU if both GPUs are busy
    .\scripts\start_ear_match_bridge.ps1 -Restart              # Force restart remote ear_match_server
#>
param(
    [int]$Port = 8778,
    [ValidateSet("cuda", "cpu")]
    [string]$RemoteDevice = "cuda",
    [int]$GpuId = 0,
    [string]$CkptDir = "",
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$KeyPath = Join-Path $HOME ".ssh\sage_1079_guard"
$RemoteHost = "root@192.168.50.223"

$cudaPrefix = if ($RemoteDevice -eq "cpu") { "CUDA_VISIBLE_DEVICES=" } else { "CUDA_VISIBLE_DEVICES=$GpuId" }
$ckptArg = if ($CkptDir) { "--ckpt-dir $CkptDir" } else { "" }

# Check if tmux session ear_match_srv is already running unless -Restart was requested
$alreadyRunning = $false
if (-not $Restart) {
    $chk = ssh -i $KeyPath -o BatchMode=yes -p 30719 $RemoteHost "tmux has-session -t ear_match_srv 2>/dev/null && echo YES || echo NO"
    if (($chk | Out-String).Trim() -eq "YES") {
        $alreadyRunning = $true
        Write-Host "[RigBot Ear Bridge] Reusing active remote tmux session 'ear_match_srv' (pass -Restart to reload)."
    }
}

if (-not $alreadyRunning) {
    Write-Host "[RigBot Ear Bridge] Starting remote ear_match_server.py on nitze_684 (device=$RemoteDevice, gpu=$GpuId, port=$Port)..."
    $innerCmd = "mkdir -p /data/local/guitar_oia_train/logs; " +
                "$cudaPrefix /data/local/guitar_oia_train/venv/bin/python -u " +
                "/data/local/guitar_oia_train/audio_match/ear_match_server.py " +
                "--host 127.0.0.1 --port $Port --device $RemoteDevice $ckptArg " +
                "2>&1 | tee /data/local/guitar_oia_train/logs/ear_match_server.log"
    $remoteCmd = "tmux kill-session -t ear_match_srv 2>/dev/null || true; tmux new-session -d -s ear_match_srv '$innerCmd'"
    ssh -i $KeyPath -o BatchMode=yes -p 30719 $RemoteHost $remoteCmd
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to start remote ear_match_server.py"
    }
    Write-Host "[RigBot Ear Bridge] Waiting for ear_match_server health check on nitze_684..."
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        $h = ssh -i $KeyPath -o BatchMode=yes -p 30719 $RemoteHost "curl -s --max-time 2 http://127.0.0.1:$Port/api/ear/health || true"
        if (($h | Out-String) -match '"ok"\s*:\s*true') {
            Write-Host "[RigBot Ear Bridge] Remote server READY: $(($h | Out-String).Trim())"
            break
        }
    }
}

Write-Host "[RigBot Ear Bridge] Opening SSH tunnel http://127.0.0.1:$Port -> nitze_684:127.0.0.1:$Port (Ctrl+C to close)..."
ssh -i $KeyPath -o ExitOnForwardFailure=yes -N -L "${Port}:127.0.0.1:${Port}" -p 30719 $RemoteHost
