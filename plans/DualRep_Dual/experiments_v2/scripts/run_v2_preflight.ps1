[CmdletBinding()]
param(
    [string]$Plan, [string]$StateRoot, [string]$QueueId,
    [ValidateSet('smoke','development','full')][string]$Profile,
    [string]$Only, [string]$Group, [string]$From, [string]$Until,
    [switch]$DryRun, [switch]$Resume, [switch]$IncludeOptional, [switch]$WithDeps,
    [string]$Python
)
& (Join-Path $PSScriptRoot 'run_v2_all.ps1') @PSBoundParameters -Stage 'preflight'
exit $LASTEXITCODE
