[CmdletBinding()]
param(
    [ValidateSet('ring4', 'ring8')]
    [string]$Split = 'ring4',
    [switch]$Preview,
    [switch]$PrepareOnly,
    [switch]$SkipTrain,
    [switch]$DryRun,
    [switch]$CopyImages,
    [string]$RunRoot,
    [string]$DataRoot,
    [string]$FtgsRoot
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..\..')).Path
$experiment = 'actor4_bass_v1_074_115'

function Resolve-Gap2Path([string]$Path) {
    if (-not [IO.Path]::IsPathRooted($Path)) { $Path = Join-Path $repo $Path }
    [IO.Path]::GetFullPath($Path)
}

if (-not $RunRoot) { $RunRoot = "output\DualRep_Dual\$experiment" }
if (-not $DataRoot) { $DataRoot = "data\DualGS_Dataset\4K_Actor4_Bass\$experiment" }
if (-not $FtgsRoot) { $FtgsRoot = Join-Path (Split-Path $repo -Parent) 'FreeTimeGSPlusPlus' }
$runs = Resolve-Gap2Path $RunRoot
$data = Resolve-Gap2Path $DataRoot
$ftgs = Resolve-Gap2Path $FtgsRoot
$ftgsOutputs = if (Test-Path -LiteralPath (Join-Path $ftgs 'ftgspp') -PathType Container) {
    Join-Path $ftgs "output\$experiment"
} else {
    $ftgs
}

$py = Join-Path $repo '.venv\Scripts\python.exe'
$gap = Join-Path $runs "gap2_roma_init\$Split"
$prepared = Join-Path $gap 'data'
$run = Join-Path $gap 'run'
$config = Join-Path $data 'A.yaml'
$heldout = Join-Path $data 'heldout'
$archive = Join-Path $run 'stage1\joints'
$jointPly = Join-Path $run 'stage1\track\ckt'
$checkpoint = Join-Path $run 'stage2\checkpoints\step_030000.pt'
$scores = Join-Path $gap 'eval'
$duogsOutputs = Join-Path $runs 'DualGS'
if (-not (Test-Path -LiteralPath $duogsOutputs -PathType Container)) {
    $duogsOutputs = Join-Path $repo "output\DualGS\$experiment"
}

function Use-Gap2UvPython {
    if (-not $env:APPDATA) { return $false }
    $fallback = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'
    if ($script:py -eq $fallback -or -not (Test-Path -LiteralPath $fallback -PathType Leaf)) {
        return $false
    }
    $script:py = $fallback
    $paths = @((Join-Path $repo '.venv\Lib\site-packages'), $repo, $env:PYTHONPATH)
    $env:PYTHONPATH = ($paths | Where-Object { $_ }) -join [IO.Path]::PathSeparator
    return $true
}

function Invoke-Gap2Python([string]$Step, [string[]]$Arguments) {
    if ($Preview) {
        $quoted = foreach ($argument in (@($script:py) + $Arguments)) {
            "'" + $argument.Replace("'", "''") + "'"
        }
        Write-Host ('& ' + ($quoted -join ' '))
        return
    }

    if (-not (Test-Path -LiteralPath $script:py -PathType Leaf) -and -not (Use-Gap2UvPython)) {
        throw "$Step requires Python. No executable found at $script:py or in the uv fallback environment."
    }
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = 1
    & $script:py @Arguments
    if ($LASTEXITCODE -eq -1073741502 -and (Use-Gap2UvPython)) {
        $global:LASTEXITCODE = 1
        & $script:py @Arguments
    }
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (Python exit code $LASTEXITCODE)." }
}

function Get-Gap2InitArguments {
    $locations = @(
        (Join-Path $ftgsOutputs "$Split\work\Actor4_Bass"),
        (Join-Path $runs "ftgspp_$Split\Actor4_Bass")
    )
    foreach ($location in $locations) {
        $ply = Join-Path $location 'init.ply'
        if (Test-Path -LiteralPath $ply -PathType Leaf) { return @('--ftgspp-init-ply', $ply) }
        $pt = Join-Path $location 'init.pt'
        if (Test-Path -LiteralPath $pt -PathType Leaf) {
            return @('--ftgspp-init-pt', $pt)
        }
    }
    if ($Preview) { return @('--ftgspp-init-ply', (Join-Path $locations[0] 'init.ply')) }
    throw "No train-only FTGS++ initialization found for $Split in $($locations -join ', ')."
}

function Invoke-Gap2Evaluation(
    [string]$Name, [string[]]$Model, [string]$ScoreDirectory, [string]$GeometryDirectory, [switch]$Lpips
) {
    if ($Preview -or -not (Test-Path -LiteralPath (Join-Path $ScoreDirectory 'scores.csv') -PathType Leaf)) {
        $command = @((Join-Path $PSScriptRoot 'actor4_bass_v1.py'), 'evaluate',
            '--source', $heldout, '--output', $ScoreDirectory) + $Model
        if ($Lpips) { $command += '--lpips' }
        Invoke-Gap2Python -Step "Evaluate held-out image quality for $Name" -Arguments $command
    } else {
        Write-Host "Using held-out image scores at $ScoreDirectory"
    }
    $command = @((Join-Path $PSScriptRoot 'eval_v1_geometry.py'), '--source', $heldout,
        '--output', $GeometryDirectory, '--model-name', $Name,
        '--run-root', $runs, '--duogs-root', $duogsOutputs, '--ftgspp-root', $ftgsOutputs) + $Model
    Invoke-Gap2Python -Step "Evaluate held-out geometry for $Name" -Arguments $command
}

$savedPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $repo
try {
    if ($PrepareOnly -or -not $SkipTrain) {
        $initArguments = @(Get-Gap2InitArguments)
        if (-not $Preview -and (Test-Path -LiteralPath $prepared)) {
            $manifest = Get-Content -LiteralPath (Join-Path $prepared 'roma_init_manifest.json') -Raw | ConvertFrom-Json
            $initPath = (Resolve-Path -LiteralPath ($initArguments[1])).ProviderPath
            $initHash = (Get-FileHash -LiteralPath $initPath -Algorithm SHA256).Hash
            if ($manifest.source_split -ne $Split -or $manifest.source_dataset -ne $data -or
                $manifest.heldout_isolated -ne $true -or $manifest.source_init_path -ne $initPath -or
                $manifest.source_init_sha256 -ne $initHash) {
                throw "Prepared data provenance does not match this run: $prepared"
            }
            Write-Host "Using prepared RoMa data at $prepared"
        } else {
            $command = @((Join-Path $PSScriptRoot 'prepare_roma_stage1_init.py'), '--v1-data', $data,
                '--split', $Split, '--output', $prepared) + $initArguments
            if (Test-Path -LiteralPath (Join-Path $ftgs 'ftgspp') -PathType Container) {
                $command += @('--ftgs-repo', $ftgs)
            }
            if ($CopyImages) { $command += '--copy' }
            Invoke-Gap2Python -Step 'Prepare RoMa initialization' -Arguments $command
        }
    }
    if ($PrepareOnly) { return }

    if (-not $SkipTrain) {
        $common = @('-m', 'DualRep_Dual.train', '--config', $config, '-s', $prepared, '-m', $run)
        if ($DryRun) { $common += '--dry-run' }
        Invoke-Gap2Python -Step 'Train Stage 1' -Arguments ($common + @('--stage', 'stage1'))
        if (-not $DryRun -or (Test-Path -LiteralPath $archive -PathType Container)) {
            Invoke-Gap2Python -Step 'Train Stage 2' -Arguments ($common + @('--stage', 'stage2', '--joints', $archive))
        } else {
            Write-Host "Skipping the Stage 2 dry run until Stage 1 produces the joints archive at $archive"
        }
    }
    if ($DryRun) { return }

    if ((Test-Path -LiteralPath $jointPly -PathType Container) -or ($Preview -and -not $SkipTrain)) {
        $jointName = "joints_roma_$Split"
        Invoke-Gap2Evaluation -Name $jointName -Model @('--ply', $jointPly) `
            -ScoreDirectory (Join-Path $gap "eval_$jointName") -GeometryDirectory (Join-Path $gap 'geometry_joints')
    }
    Invoke-Gap2Evaluation -Name "A_roma_$Split" -Model @('--checkpoint', $checkpoint, '--joints', $archive) `
        -ScoreDirectory $scores -GeometryDirectory (Join-Path $gap 'geometry') -Lpips
} finally {
    $env:PYTHONPATH = $savedPythonPath
    Pop-Location
}
