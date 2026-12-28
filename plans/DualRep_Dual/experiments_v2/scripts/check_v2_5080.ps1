# Read-only monitor for the independent 5080 retry batch (Windows PowerShell 5.1).
[CmdletBinding()]
param(
    [string]$RunDir,
    [ValidateRange(0,86400)][int]$WatchSeconds = 0,
    [ValidateRange(1,1440)][int]$QuietMinutes = 30
)
$ErrorActionPreference = 'Stop'
if (!$RunDir) {
    $latest = Get-ChildItem 'E:\3dgs-exp\DualRep-V2-runs\actor4-5080-retry-*\progress.log' -File |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$latest) { throw 'No 5080 retry log found. Specify -RunDir.' }
    $RunDir = $latest.DirectoryName
}
$progress = Join-Path $RunDir 'progress.log'
Write-Host $progress
do {
    $lines = @(Get-Content -LiteralPath $progress -Encoding UTF8)
    $tasks = [ordered]@{}
    $end = $null
    foreach ($line in $lines) {
        if ($line -match '^(\S+) START (\S+)$') {
            $tasks[$Matches[2]] = @{State='ACTIVE'; Start=[datetime]$Matches[1]}
            $end = $null
        } elseif ($line -match '^\S+ EXIT (\S+) code=(-?\d+)$') {
            $name = $Matches[1]
            $code = [long]$Matches[2]
            $state = if ($code -eq 0) { 'OK' } else { 'FAILED' }
            $tasks[$name] = @{State=$state; Code=$code}
        } elseif ($line -match '^SKIP (\S+)') {
            $tasks[$Matches[1]] = @{State='SKIP'}
        } elseif ($line -match '^(Incomplete:|Local training and 11 scores finished\.)') {
            $end = $line
        }
    }

    Write-Host "---- $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ----" -ForegroundColor Cyan
    foreach ($name in $tasks.Keys) {
        $task = $tasks[$name]
        if ($task.State -eq 'OK') { continue }
        if ($task.State -eq 'SKIP') { Write-Host "SKIP    $name" -ForegroundColor Yellow; continue }
        $stem = Join-Path $RunDir $name
        if ($task.State -eq 'FAILED') {
            $why = "code=$($task.Code)"
            if ($task.Code -in -1073741819,3221225477) { $why += ' 0xC0000005 ACCESS_VIOLATION' }
            Write-Host "FAILED  $name  $why" -ForegroundColor Red
            if (Test-Path -LiteralPath "$stem.stderr.log") {
                $err = Get-Content -LiteralPath "$stem.stderr.log" -Tail 20 -Encoding UTF8 |
                    Where-Object { $_ -match '^\w*(Error|Exception):' } | Select-Object -Last 1
                if ($err) { Write-Host "  $err" -ForegroundColor Red }
            }
        } else {
            # This launcher logs no PID. A matching start time is a hint, not proof.
            $workers = @(Get-Process -Name python* -ErrorAction SilentlyContinue |
                Where-Object { $_.StartTime -and [math]::Abs(($_.StartTime - $task.Start).TotalSeconds) -le 30 })
            if ($workers) {
                Write-Host "ACTIVE? $name  possible Python PID $($workers.Id -join ',')" -ForegroundColor Cyan
            } elseif ((Get-Date) -gt $task.Start.AddSeconds(30)) {
                Write-Host "CHECK   $name  no matching Python process and no EXIT" -ForegroundColor Red
            } else { Write-Host "START   $name" }
        }
        $log = "$stem.stdout.log"
        if ($name -like 'bind-*') {
            $ck = Get-ChildItem -Path "$stem\stage2\checkpoints\step_*.pt" -File -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending | Select-Object -First 1
            if ($ck) { Write-Host "  Checkpoint file: $($ck.Name)" }
        }
        if (Test-Path -LiteralPath $log) {
            $tail = Get-Content -LiteralPath $log -Encoding UTF8 -Tail 1
            if ($tail) { Write-Host "  $tail" }
            if ($task.State -eq 'ACTIVE' -and $name -like 'bind-*') {
                $updated = (Get-Item -LiteralPath $log).LastWriteTime
                Write-Host "  Last stdout write: $updated"
                if ($updated -lt (Get-Date).AddMinutes(-$QuietMinutes)) {
                    Write-Host "  QUIET  stdout unchanged for at least $QuietMinutes min" -ForegroundColor Yellow
                }
            }
        }
    }
    $ok = @($tasks.Values | Where-Object State -eq 'OK').Count
    $failed = @($tasks.Values | Where-Object State -eq 'FAILED').Count
    $skip = @($tasks.Values | Where-Object State -eq 'SKIP').Count
    Write-Host "OK=$ok  FAILED=$failed  SKIP=$skip"
    if ($end) {
        if ($end -like 'Incomplete:*') { Write-Host $end -ForegroundColor Red }
        else { Write-Host $end -ForegroundColor Green }
        break
    }
    if ('ACTIVE' -notin $tasks.Values.State) {
        Write-Host 'CHECK   no active task or final marker yet' -ForegroundColor Yellow
    }
    if (Test-Path -LiteralPath "$RunDir\launch-error.log") {
        Get-Content -LiteralPath "$RunDir\launch-error.log" -Tail 4
    }
    if (!$WatchSeconds) { break }
    Start-Sleep -Seconds $WatchSeconds
} while ($true)
