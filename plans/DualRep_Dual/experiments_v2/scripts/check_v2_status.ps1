# Read-only Windows PowerShell 5.1 monitor. No training, lock changes or checkpoint loads.
[CmdletBinding()]
param(
    [string]$Runs = 'E:\3dgs-exp\DualRep-V2-runs',
    [ValidatePattern('^actor4-[A-Za-z0-9_-]+$')][string]$QueueId,
    [ValidateRange(0,86400)][int]$WatchSeconds = 0,
    [ValidateRange(1,1440)][int]$QuietMinutes = 30
)
$ErrorActionPreference = 'Stop'
if (!$QueueId) {
    $latest = Get-ChildItem -Path "$Runs\actor4-5090D-*\state\*\experiment_status.json" -File |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$latest) { throw 'No 5090D journal found. Check -Runs or specify -QueueId.' }
    $QueueId = $latest.Directory.Name
}
$file = Join-Path $Runs "$QueueId\state\$QueueId\experiment_status.json"

function Show-AccessViolationEvent($Task) {
    if (!$Task.end) { return }
    $end = ([datetimeoffset]$Task.end).LocalDateTime
    $start = ([datetimeoffset]$Task.start).LocalDateTime
    if ($start -lt $end.AddMinutes(-5)) { $start = $end.AddMinutes(-5) }
    $filter = @{LogName='Application'; Id=1000; StartTime=$start; EndTime=$end.AddSeconds(10)}
    # The queue may track a venv launcher, with a different PID from the Python worker.
    try {
        foreach ($event in Get-WinEvent -FilterHashtable $filter -ErrorAction Stop) {
            $fields = $event.Properties.Value
            if ($fields[0] -eq 'python.exe' -and $fields[6] -match '^(0x)?c0000005$') {
                Write-Host "  Event 1000 near exit (candidate) $($event.TimeCreated) module=$($fields[3]) PID(hex)=$($fields[8])"
            }
        }
    } catch {
        if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { Write-Warning $_.Exception.Message }
    }
}

function Get-TrainingArgument($Row, $Name) {
    $index = [array]::IndexOf([object[]]$Row.argv, $Name)
    if ($index -ge 0) { return $Row.argv[$index+1] }
}

do {
    $j = Get-Content -LiteralPath $file -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($j.queue_id -ne $QueueId -or !$j.selection) { throw "Check journal $file" }
    $done = 0
    Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $QueueId" -ForegroundColor Cyan
    foreach ($id in $j.selection) {
        $t = $j.tasks.$id
        if ($t.status -eq 'completed') { $done++; continue }
        if ($t.status -eq 'pending') { continue }
        $alert = $t.status -ne 'running'
        $label = $t.status
        if ($t.status -eq 'running') {
            $proc = if ($t.child_pid) { Get-Process -Id $t.child_pid -ErrorAction SilentlyContinue }
            $start = ([datetimeoffset]$t.start).LocalDateTime
            if (!$proc -or $proc.ProcessName -notlike 'python*' -or
                !$proc.StartTime -or [math]::Abs(($proc.StartTime-$start).TotalSeconds) -gt 120) {
                $alert = $true
                $label = 'CHECK PID - possible interruption, verify descendants before recovery'
            } elseif ($t.stdout -and (Test-Path -LiteralPath $t.stdout)) {
                $age = ((Get-Date) - (Get-Item -LiteralPath $t.stdout).LastWriteTime).TotalMinutes
                if ($age -ge $QuietMinutes) { $label = "QUIET - PID live, stdout idle $([int]$age) min, check progress" }
            }
        }
        $color = if ($alert) { 'Red' } else { 'Yellow' }
        Write-Host "$id  $label  PID=$($t.child_pid)  $($t.reason)" -ForegroundColor $color
        if ($t.stdout -and (Test-Path -LiteralPath $t.stdout)) {
            Get-Content -LiteralPath $t.stdout -Encoding UTF8 -Tail 1
        }
        if (!$alert) { continue }
        if ($t.stderr) { Write-Host "  stderr=$($t.stderr)" }
        if ($t.returncode -in 3221225477L,-1073741819L) {
            Write-Host '  ACCESS VIOLATION 0xC0000005' -ForegroundColor Red
            Show-AccessViolationEvent $t
        }
        if ($t.argv -notcontains 'binding-train') { continue }
        $out = Get-TrainingArgument $t '--out'
        $dir = Join-Path $out 'stage2\checkpoints'
        $ck = if (Test-Path -LiteralPath $dir) {
            Get-ChildItem -LiteralPath $dir -File | Where-Object Name -Match '^step_\d{6}\.pt$' |
                Sort-Object Name -Descending | Select-Object -First 1
        }
        $warm = Get-TrainingArgument $t '--warmup'
        if (!$ck) { Write-Host "  No child checkpoint. Check shared warmup $warm"; continue }
        $archive = Get-TrainingArgument $t '--archive'
        $field = Get-TrainingArgument $t '--field'
        Write-Host '  CPU preflight from DuoGS root (candidate only):'
        Write-Host ('.\.venv\Scripts\python.exe -B .\plans\DualRep_Dual\experiments_v2\scripts\resume_binding --resume "{0}" --archive "{1}" --warmup "{2}" --field "{3}"' -f $ck.FullName,$archive,$warm,$field)
    }
    Write-Host "Completed $done/$($j.selection.Count)  partial=$($j.partial)"
    if ($done -eq $j.selection.Count -and $j.partial -eq $false) { Write-Host 'QUEUE COMPLETE' -ForegroundColor Green }
    if (!$WatchSeconds -or $null -ne $j.partial) { break }
    Start-Sleep -Seconds $WatchSeconds
} while ($true)
