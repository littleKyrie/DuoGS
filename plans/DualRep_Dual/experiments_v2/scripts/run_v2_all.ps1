[CmdletBinding()]
param(
    [string]$Plan, [string]$StateRoot, [string]$QueueId,
    [ValidateSet('smoke','development','full')][string]$Profile,
    [string]$Only, [string]$Group, [string]$From, [string]$Until,
    [switch]$DryRun, [switch]$Resume, [switch]$IncludeOptional, [switch]$WithDeps,
    [string]$Python
    , [string]$Stage
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $local = Join-Path $PSScriptRoot '..\..\..\..\.venv\Scripts\python.exe'
    $Python = if (Test-Path -LiteralPath $local -PathType Leaf) { $local } else { 'python' }
}
$cli = Join-Path $PSScriptRoot 'v2_queue.py'
$arguments = @('-B', $cli)
if (-not $Plan) {
    if ($StateRoot -or $QueueId -or $Resume) { throw 'Missing -Plan; no tasks started.' }
    if (-not $Profile) { $Profile = 'development' }
    $repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
    $source = Join-Path $repo 'output\DualRep_Dual\actor4_bass_v1_074_115\gap2_roma_init\ring4'
    $QueueId = 'actor4-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N')
    $fresh = Join-Path (Split-Path -Parent $repo) ('DualRep-V2-runs\' + $QueueId)
    $Plan = Join-Path $fresh 'plan.json'
    $StateRoot = Join-Path $fresh 'state'
    $out = Join-Path $fresh 'outputs'
    $exe = (Get-Command $Python -ErrorAction Stop).Source
    Write-Host "Profile=$Profile QueueId=$QueueId Plan=$Plan Output=$out StateRoot=$StateRoot"
    & $Python -B (Join-Path $PSScriptRoot 'v2.py') actor4-plan --source $source --python $exe --out-root $out --plan-file $Plan --profile $Profile --seed 17
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $WithDeps = $true
}
foreach ($pair in @(
    @('--plan', $Plan), @('--state-root', $StateRoot), @('--queue-id', $QueueId),
    @('--profile', $Profile), @('--only', $Only), @('--group', $Group),
    @('--from', $From), @('--until', $Until), @('--stage', $Stage)
)) {
    if ($pair[1]) { $arguments += $pair[0], $pair[1] }
}
if ($DryRun -or (-not $QueueId -and -not $Resume)) { $arguments += '--dry-run' }
if ($Resume) { $arguments += '--resume' }
if ($IncludeOptional) { $arguments += '--include-optional' }
if ($WithDeps) { $arguments += '--with-deps' }
& $Python @arguments
exit $LASTEXITCODE
