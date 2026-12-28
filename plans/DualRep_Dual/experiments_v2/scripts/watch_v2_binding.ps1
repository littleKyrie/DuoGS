# Windows PowerShell 5.1. Attach to one manual V2 Binding run, never to a queue.
# Without -AutoResume this only prints one read-only snapshot.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$RunDir,
    [switch]$AutoResume,
    [ValidateRange(1,86400)][int]$WatchSeconds = 60,
    [ValidateRange(0,100000)][int]$MaxSameCheckpoint = 3,
    [string]$Worktree = 'E:\3dgs-exp\DuoGS-v2-7a24132'
)
$ErrorActionPreference = 'Stop'
$RunDir = (Get-Item -LiteralPath $RunDir).FullName
$root = "$RunDir-auto"
$python = [IO.Path]::GetFullPath("$PSScriptRoot\..\..\..\..\.venv\Scripts\python.exe")
$runner = Join-Path $Worktree 'plans\DualRep_Dual\experiments_v2\scripts\resume_binding'
$record = Get-Content -LiteralPath "$RunDir\run.json" -Encoding UTF8 -Raw | ConvertFrom-Json
$goal = [int]$record.config.train.iterations
if ($record.experiment.kind -ne 'binding-child' -or $goal -le 0) {
    throw 'Specify a manual Binding child directory containing run.json.'
}

function Write-WatchEvent([string]$Message) {
    $line = "$(Get-Date -Format s) $Message"
    Write-Host $line
    if ($AutoResume) { Add-Content -LiteralPath "$root\events.log" -Value $line -Encoding UTF8 }
}

function Get-BindingWorkers([string]$Path) {
    # A venv launcher and its worker can both match. Never treat a CIM failure as an exit.
    $pattern = '(?:^|\s)--out(?:\s+|=)"?' + [regex]::Escape($Path) + '\\?"?(?:\s|$)'
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction Stop |
        Where-Object { $_.CommandLine -match $pattern }
}

function Get-LastBindingRow([string]$Path) {
    $log = "$Path\stage2\train_log.jsonl"
    if (Test-Path -LiteralPath $log) {
        $line = Get-Content -LiteralPath $log -Encoding UTF8 -Tail 1
        if ($line) {
            try { return ($line | ConvertFrom-Json -ErrorAction Stop) }
            catch { Write-Warning "Cannot parse latest row in $log (possibly still being written)." }
        }
    }
}

function Get-BindingCheckpoint([string]$Path, [string]$Fallback) {
    $folder = "$Path\stage2\checkpoints"
    if (Test-Path -LiteralPath $folder) {
        $file = Get-ChildItem -LiteralPath $folder -File -Filter 'step_*.pt' |
            Where-Object Name -Match '^step_\d{6}\.pt$' |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($file) { return $file.FullName }
    }
    # The child may have exited before it wrote its first new checkpoint.
    return $Fallback
}

function Invoke-BindingWatch {
    $current = $RunDir
    $fallback = [string]$record.resume.checkpoint
    $number = 0
    $same = 0
    $previous = ''
    $child = $null
    $attempt = $null
    # Reattach after the console was closed, using the original -RunDir.
    if (Test-Path -LiteralPath $root) {
        foreach ($folder in (Get-ChildItem -LiteralPath $root -Directory |
            Where-Object Name -Match '^attempt_\d+$' | Sort-Object { [int]$_.Name.Substring(8) })) {
            $attempt = $folder.FullName
            $number = [int]$folder.Name.Substring(8)
            $current = "$attempt\out"
            $fallback = (Get-Content -LiteralPath "$attempt\checkpoint.txt" -Raw -Encoding UTF8).Trim()
            if ($previous -eq $fallback) { $same++ } else { $same = 1 }
            $previous = $fallback
        }
    }
    Write-Host "Binding $($record.experiment.group)  $current"
    while ($true) {
        $workers = @(Get-BindingWorkers $current)
        $row = Get-LastBindingRow $current
        $progress = if ($row) { "step=$($row.step)/$goal loss=$($row.loss)" } else { 'waiting for first log' }
        $alive = $workers.Count -gt 0 -or ($child -and !$child.HasExited)
        if ($alive) {
            Write-Host "$(Get-Date -Format T) RUNNING pid=$($workers.ProcessId -join ',') $progress"
            if (!$AutoResume) { return }
            Start-Sleep -Seconds $WatchSeconds
            continue
        }

        $exitCode = $null
        if ($child) {
            $child.WaitForExit()
            $exitCode = $child.ExitCode
            Write-WatchEvent "EXIT attempt=$number code=$exitCode $progress"
            $child = $null
        }
        $terminal = Join-Path $current ('stage2\checkpoints\step_{0:D6}.pt' -f $goal)
        $hasCache = Test-Path -LiteralPath "$current\cache.json" -PathType Leaf
        $hasFinal = Test-Path -LiteralPath $terminal -PathType Leaf
        if ($hasCache -or $hasFinal) {
            if ($hasCache -and $hasFinal -and $row.step -eq $goal -and
                ($null -eq $exitCode -or $exitCode -eq 0)) {
                Write-WatchEvent "COMPLETE $progress  final run: $current"
                return
            }
            throw "Inconsistent end markers in $current. Inspect final checkpoint and cache.json before retrying."
        }

        $ck = Get-BindingCheckpoint $current $fallback
        Write-WatchEvent "STOPPED $progress  checkpoint=$ck"
        if (!$AutoResume) { return }
        if ($exitCode -eq -1073741510) { throw 'Training was interrupted (Ctrl+C). Review before continuing.' }
        if ($attempt -and (Test-Path -LiteralPath "$attempt\stderr.log")) {
            $tail = Get-Content -LiteralPath "$attempt\stderr.log" -Encoding UTF8 -Tail 20
            if ($tail) {
                Write-Host ($tail -join [Environment]::NewLine) -ForegroundColor Yellow
                if ($tail -match 'FloatingPointError|non[- ]?finite|\bNaN\b|out of memory|No space left|busy Windows resource lock|KeyboardInterrupt') {
                    throw "Review $attempt\stderr.log before continuing."
                }
            }
        }
        if (!$ck -or !(Test-Path -LiteralPath $ck -PathType Leaf)) {
            throw 'No saved Binding child checkpoint. A shared warmup requires a separate branch command.'
        }
        if ($ck -ne $previous) { $same = 0 }
        if ($MaxSameCheckpoint -and $same -ge $MaxSameCheckpoint) {
            throw "No checkpoint progress after $same launches from $ck. Inspect $attempt\stderr.log."
        }

        # Use the real CPU restore path. Never skip a rejected checkpoint or restart from scratch.
        Write-WatchEvent "CHECK $ck"
        & $python -B -u $runner --resume $ck
        if ($LASTEXITCODE -ne 0) { throw "Checkpoint preflight failed ($LASTEXITCODE). No training started." }
        if (@(Get-BindingWorkers $current).Count -or (Test-Path -LiteralPath "$current\cache.json")) { continue }
        if ((Get-BindingCheckpoint $current $fallback) -ne $ck) { continue }

        $number++
        $same++
        $previous = $fallback = $ck
        $attempt = Join-Path $root ('attempt_{0:D4}' -f $number)
        New-Item -ItemType Directory -Path $attempt | Out-Null
        Set-Content -LiteralPath "$attempt\checkpoint.txt" -Encoding UTF8 -Value $ck
        $current = "$attempt\out"
        $arguments = @('-B','-u',('"{0}"' -f $runner),'--resume',('"{0}"' -f $ck),
                       '--out',('"{0}"' -f $current),'--run')
        Write-WatchEvent "START attempt=$number from=$ck out=$current"
        $child = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $Worktree -WindowStyle Hidden -PassThru -RedirectStandardOutput "$attempt\stdout.log" -RedirectStandardError "$attempt\stderr.log"
        # Windows PowerShell needs a retained handle to read ExitCode after polling.
        $null = $child.Handle
        Start-Sleep -Seconds $WatchSeconds
    }
}

$lease = $null
try {
    if ($AutoResume) {
        foreach ($path in $python,$runner) {
            if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
        }
        [IO.Directory]::CreateDirectory($root) | Out-Null
        # An OS file handle releases on exit, including when this watcher crashes.
        $lease = [IO.File]::Open("$root\watch.lock", 'OpenOrCreate', 'ReadWrite', 'None')
        Write-Host "Auto-resume enabled. Stop this watcher before interrupting training. Logs: $root"
    }
    Invoke-BindingWatch
} catch {
    if ($lease) { Write-WatchEvent "HALT $($_.Exception.Message)" }
    throw
} finally {
    if ($lease) { $lease.Dispose() }
}
