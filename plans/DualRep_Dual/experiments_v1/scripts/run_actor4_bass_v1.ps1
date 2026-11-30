[CmdletBinding()]
param(
    [ValidateSet('Setup', 'Prepare', 'Train', 'Evaluate', 'Compare', 'Report')]
    [string]$Task = 'Setup',
    [ValidateSet('Dense', 'DuoGS', 'A', 'A0', 'Ring8', 'Ring4', 'Arc4', 'DuoGSFull', 'Joints', 'Ftgspp')]
    [string[]]$Model,
    [ValidateSet('Dense', 'DuoGS', 'A', 'A0', 'Ring8', 'Ring4', 'Arc4', 'DuoGSFull', 'Joints', 'Ftgspp')]
    [string]$Against,
    [ValidateSet('dense', 'ring8', 'ring4', 'arc4')]
    [string]$Split,
    [string]$DataRoot,
    [string]$RunRoot,
    [string]$ScoreRoot,
    [string]$InputRoot,
    [string]$FtgsRepo,
    [string]$FtgsPython,
    [switch]$CopyImages,
    [switch]$SkipLpips,
    [switch]$RecordVram,
    [switch]$Foreground,
    [switch]$Preview
)

$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..\..') -ErrorAction Stop).Path
if (-not (Test-Path -LiteralPath (Join-Path $repo 'DualRep_Dual\train.py') -PathType Leaf)) {
    throw "DuoGS repository root not found at $repo"
}

function Resolve-Actor4Path([string]$Path) {
    if (-not [IO.Path]::IsPathRooted($Path)) { $Path = Join-Path $repo $Path }
    [IO.Path]::GetFullPath($Path)
}

function Get-Actor4RunPath([string]$Preferred, [string]$Previous) {
    if ((Test-Path -LiteralPath $Preferred) -or -not (Test-Path -LiteralPath $Previous)) {
        return $Preferred
    }
    $Previous
}

function Get-Actor4LayoutPaths([string]$Layout) {
    $repLayout = Join-Path $dualRepOutputs $Layout
    $ftgsLayout = Join-Path $ftgsOutputs $Layout
    $suffix = if ($Layout -eq 'dense') { '' } else { "_$Layout" }
    $oldDuoGS = if ($Layout -eq 'dense') { 'DuoGS_shared' } else { "DuoGS_$Layout" }
    $paths = @{
        Joints = Get-Actor4RunPath (Join-Path $repLayout 'Joints') (Join-Path $runs "joints_$Layout")
        DuoGS = Get-Actor4RunPath (Join-Path $dualGsOutputs $Layout) (Join-Path $runs $oldDuoGS)
        A = Get-Actor4RunPath (Join-Path $repLayout 'A') (Join-Path $runs "A$suffix")
        A0 = Get-Actor4RunPath (Join-Path $repLayout 'A0') (Join-Path $runs "A0$suffix")
        FtgsInput = Join-Path $ftgsLayout 'input'
        FtgsWork = Join-Path $ftgsLayout 'work'
        FtgsPly = Join-Path $ftgsLayout 'ply'
    }
    # Keep older ftgspp inputs, run files, and exports together because its config stores absolute paths.
    if (-not (Test-Path -LiteralPath $paths.FtgsInput) -and
        -not (Test-Path -LiteralPath $paths.FtgsWork) -and
        -not (Test-Path -LiteralPath $paths.FtgsPly)) {
        $oldInput = Join-Path $runs "ftgspp_inputs\$Layout"
        $oldWork = Join-Path $runs "ftgspp_$Layout"
        $oldPly = Join-Path $runs "ftgspp_${Layout}_ply"
        if ((Test-Path -LiteralPath $oldInput) -or (Test-Path -LiteralPath $oldWork) -or
            (Test-Path -LiteralPath $oldPly)) {
            $paths.FtgsInput = $oldInput
            $paths.FtgsWork = $oldWork
            $paths.FtgsPly = $oldPly
        }
    }
    $paths
}

$py = Join-Path $repo '.venv\Scripts\python.exe'
$tool = Join-Path $PSScriptRoot 'actor4_bass_v1.py'
$data = Join-Path $repo 'data\DualGS_Dataset\4K_Actor4_Bass\actor4_bass_v1_074_115'
$experiment = 'actor4_bass_v1_074_115'
$defaultRuns = Join-Path $repo "output\DualRep_Dual\$experiment"
$runs = $defaultRuns
if ($DataRoot) { $data = Resolve-Actor4Path $DataRoot }
if ($RunRoot) { $runs = Resolve-Actor4Path $RunRoot }
if ($runs.TrimEnd('\') -eq $defaultRuns) {
    $dualRepOutputs = $runs
    $dualGsOutputs = Join-Path $repo "output\DualGS\$experiment"
    $ftgsOutputs = Join-Path $repo "output\FreeTimeGSPlusPlus\$experiment"
} else {
    $dualRepOutputs = Join-Path $runs 'DualRep_Dual'
    $dualGsOutputs = Join-Path $runs 'DualGS'
    $ftgsOutputs = Join-Path $runs 'FreeTimeGSPlusPlus'
}
$densePaths = Get-Actor4LayoutPaths 'dense'
$dense = $densePaths.Joints
$archive = Join-Path $dense 'stage1\joints'
$base = $densePaths.DuoGS
$a = $densePaths.A
$a0 = $densePaths.A0
$fullBase = Get-Actor4RunPath (Join-Path $dualGsOutputs 'dense_full') (Join-Path $runs 'DuoGS_full')
$scores = Join-Path $runs 'eval'
$inputData = Join-Path $repo 'data\DualGS_Dataset\4K_Actor4_Bass\image_white_undistortion'
if ($ScoreRoot) { $scores = Resolve-Actor4Path $ScoreRoot }
if ($InputRoot) { $inputData = Resolve-Actor4Path $InputRoot }
$ftgsRoot = Join-Path (Split-Path $repo -Parent) 'FreeTimeGSPlusPlus'
if ($FtgsRepo) { $ftgsRoot = Resolve-Actor4Path $FtgsRepo }
$ftgsExe = Join-Path $ftgsRoot '.venv\Scripts\python.exe'
if ($FtgsPython) { $ftgsExe = Resolve-Actor4Path $FtgsPython }

if ($RecordVram -and $Task -ne 'Train') { throw '-RecordVram requires -Task Train.' }
if ($Split -and $Task -notin @('Train', 'Evaluate', 'Compare')) {
    throw '-Split requires -Task Train, Evaluate, or Compare.'
}

if ($Task -eq 'Setup') {
    Set-Location -LiteralPath $repo
    Write-Host "DuoGS: $repo"
    Write-Host "Data:  $data"
    Write-Host "DualRep_Dual output: $dualRepOutputs"
    Write-Host "DualGS output: $dualGsOutputs"
    Write-Host "FreeTimeGSPlusPlus output: $ftgsOutputs"
    Write-Host "Reports and batch logs: $runs"
    return
}

function Invoke-Actor4Python([string[]]$Arguments, [string]$Interpreter = $py, [string]$Step = $Task) {
    if ($Preview) {
        $quoted = foreach ($argument in (@($Interpreter) + $Arguments)) {
            "'" + $argument.Replace("'", "''") + "'"
        }
        Write-Host ('& ' + ($quoted -join ' '))
        return
    }
    # Native tools may use stderr for progress. Use their exit code to detect failure.
    $ErrorActionPreference = 'Continue'
    & $Interpreter @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed (Python exit code $LASTEXITCODE)."
    }
}

function ConvertTo-Actor4QuotedString([string]$Value) {
    "'" + $Value.Replace("'", "''") + "'"
}

function Start-Actor4BackgroundTrain($Parameters, [string]$ScriptPath) {
    $jobName = 'train-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $directory = Join-Path $runs "batch_logs\$jobName"
    [void][IO.Directory]::CreateDirectory($directory)
    $stdout = Join-Path $directory 'stdout.log'
    $stderr = Join-Path $directory 'stderr.log'
    $status = Join-Path $directory 'exit_code.txt'
    $forwarded = foreach ($key in $Parameters.Keys) {
        $value = $Parameters[$key]
        if ($key -in @('Foreground', 'Preview')) { continue }
        if ($value -is [Management.Automation.SwitchParameter]) {
            if ($value.IsPresent) { "-$key" }
        } else {
            $quoted = foreach ($part in @($value)) { ConvertTo-Actor4QuotedString $part }
            "-$key " + ($quoted -join ',')
        }
    }
    $invocation = '& ' + (ConvertTo-Actor4QuotedString $ScriptPath) + ' -Foreground ' + ($forwarded -join ' ')
    $statusLiteral = ConvertTo-Actor4QuotedString $status
    $worker = @"
`$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new(`$false)
`$env:PYTHONIOENCODING = 'utf-8'
`$env:PYTHONUNBUFFERED = '1'
try {
    $invocation
    [IO.File]::WriteAllText($statusLiteral, '0')
    exit 0
} catch {
    [Console]::Error.WriteLine((`$_ | Out-String))
    [IO.File]::WriteAllText($statusLiteral, '1')
    exit 1
}
"@
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($worker))
    $engineName = if ($PSVersionTable.PSEdition -eq 'Core') { 'pwsh.exe' } else { 'powershell.exe' }
    $launch = @{
        FilePath = Join-Path $PSHOME $engineName
        ArgumentList = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encoded)
        WorkingDirectory = $repo
        RedirectStandardOutput = $stdout
        RedirectStandardError = $stderr
        WindowStyle = 'Hidden'
        PassThru = $true
        ErrorAction = 'Stop'
    }
    $process = Start-Process @launch
    Write-Host "Started training batch in the background (PID $($process.Id))."
    Write-Host "Output: $stdout"
    Write-Host "Errors: $stderr"
    Write-Host "Exit status: $status"
}

function Get-Actor4FtgsPaths($Entry) {
    @{
        Input = $Entry.Input
        Work = $Entry.Work
        Training = Join-Path $Entry.Work 'Actor4_Bass'
        Config = Join-Path $Entry.Work 'Actor4_Bass.toml'
    }
}

function Get-Actor4TrainingStatus([string]$Name, $Entry, [string]$Layout) {
    $kind = 'duogs'
    if ($Entry.Split) { $kind = 'joints' }
    elseif ($Entry.Config) { $kind = 'skins' }
    elseif ($Name -eq 'DuoGSFull') { $kind = 'duogs-full' }
    elseif ($Name -eq 'Ftgspp') { $kind = 'ftgspp' }
    $arguments = @($tool, 'training-status', '--kind', $kind, '--run', $Entry.Run)
    if ($kind -eq 'ftgspp') {
        $paths = Get-Actor4FtgsPaths $Entry
        $arguments += @('--work', $paths.Work, '--prepared', $paths.Input, '--source', $data, '--split', $Layout)
    }
    Invoke-Actor4Python -Interpreter $statusPython -Arguments $arguments -Step "Checking $Name outputs" |
        ConvertFrom-Json -ErrorAction Stop
}

function Save-Actor4PartialOutput([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    $boundary = foreach ($root in @($runs, $dualGsOutputs, $ftgsOutputs)) {
        if (Test-Path -LiteralPath $root -PathType Container) {
            $prefix = (Resolve-Path -LiteralPath $root).Path.TrimEnd('\') + '\'
            if ($item.FullName.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
                $prefix
                break
            }
        }
    }
    if (-not $boundary) {
        throw "Refusing to move output outside the run root: $Path"
    }
    # Preserve partial results by renaming them in place. Do not traverse links.
    $parent = Split-Path -Parent $item.FullName
    $candidate = $item
    while ($candidate.FullName.StartsWith($boundary, [StringComparison]::OrdinalIgnoreCase)) {
        if ($candidate.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Refusing to move a linked output: $($candidate.FullName)"
        }
        $candidate = Get-Item -LiteralPath (Split-Path -Parent $candidate.FullName) -Force -ErrorAction Stop
    }
    $name = "$($item.Name).incomplete-$([Guid]::NewGuid().ToString('N'))"
    $destination = Join-Path $parent $name
    if ((Split-Path -Parent ([IO.Path]::GetFullPath($destination))) -ne $parent) {
        throw "Unexpected backup location: $destination"
    }
    Rename-Item -LiteralPath $item.FullName -NewName $name -ErrorAction Stop
    Write-Host "Preserved incomplete output: $destination"
}

function Get-Actor4VramPath([string]$Run) {
    $path = "$Run.vram.csv"
    if (Test-Path -LiteralPath $path) { return "$Run.retry-$([Guid]::NewGuid().ToString('N')).vram.csv" }
    $path
}

function Invoke-Actor4FtgsTraining($Entry, [string]$Layout, $State) {
    $paths = Get-Actor4FtgsPaths $Entry
    $ftgsInput = $paths.Input
    $ftgsWork = $paths.Work
    $ftgsRun = $paths.Training
    $ftgsConfig = $paths.Config
    $bakeTool = Join-Path $PSScriptRoot 'export_ftgspp_ply.py'
    $phase = if ($Preview) { 'prepare' } else { $State.phase }
    if (-not $Preview) { Save-Actor4PartialOutput $Entry.Run }
    if ($phase -eq 'prepare') {
        if (-not $Preview) {
            Save-Actor4PartialOutput $ftgsWork
            if (-not $State.input_ready) { Save-Actor4PartialOutput $ftgsInput }
        }
        if ($State.input_ready) { Write-Host "Reusing prepared FTGS++ input: $ftgsInput" }
        else {
            Invoke-Actor4Python -Arguments @($tool, 'prepare-ftgspp', '--source', $data,
                '--split', $Layout, '--output', $ftgsInput) -Step 'FTGS++ input preparation'
        }
    }
    if ($Preview) { Write-Host "FTGS++ working directory: $ftgsRoot" }
    else { Push-Location -LiteralPath $ftgsRoot }
    try {
        if ($phase -eq 'prepare') {
            $converter = Join-Path $ftgsRoot 'scripts\convert_dualgs.py'
            $manifest = Get-Content -Raw -LiteralPath (Join-Path $data 'manifest.json') -ErrorAction Stop | ConvertFrom-Json
            $lastCam = $manifest.views.$Layout.Count - 1
            if ($lastCam -lt 1) { throw "Missing camera layout $Layout in the dataset manifest." }
            Invoke-Actor4Python -Interpreter $ftgsExe -Step 'FTGS++ conversion' -Arguments @(
                $converter, '--dataset', $ftgsInput, '--scene', 'Actor4_Bass', '--out', $ftgsWork,
                '--frame-start', '74', '--frame-end', '116', '--fps', '30', '--scale', '1',
                '--train-cameras', "0-$lastCam", '--points-source', 'roma', '--keyframe-stride', '10',
                '--iterations', '30000', '--num-gaussians', '120000', '--eval-every', '0', '--convert-only'
            )
            if ($Preview) {
                Write-Host "Apply V1 TOML settings in $ftgsConfig (max_duration=1, marginal_gating=true, eval_cameras=[])."
            } else {
                $config = [IO.File]::ReadAllText($ftgsConfig)
                if (-not $config.Contains('max_duration = inf') -or
                    -not $config.Contains('marginal_gating = false') -or
                    -not $config.Contains('eval_cameras = [0]')) { throw "Unexpected converter defaults in $ftgsConfig" }
                $config = $config.Replace('max_duration = inf', 'max_duration = 1').
                    Replace('marginal_gating = false', 'marginal_gating = true').
                    Replace('eval_cameras = [0]', 'eval_cameras = []')
                [IO.File]::WriteAllText($ftgsConfig, $config, [Text.UTF8Encoding]::new($false))
            }

            Invoke-Actor4Python -Interpreter $ftgsExe -Arguments @('-m', 'ftgspp.data.prep', $ftgsConfig) -Step 'FTGS++ memmap preparation'
            Invoke-Actor4Python -Interpreter $ftgsExe -Arguments @('-m', 'ftgspp.init.points', $ftgsConfig) -Step 'FTGS++ RoMa point generation'
            Invoke-Actor4Python -Interpreter $ftgsExe -Arguments @('-m', 'ftgspp.init', $ftgsConfig, $ftgsRun) -Step 'FTGS++ Gaussian initialization'
        }
        if ($phase -ne 'export') {
            if ($phase -eq 'train') {
                Write-Host "Restarting FTGS++ training from $ftgsRun\init.pt"
                Save-Actor4PartialOutput (Join-Path $ftgsRun 'train.log')
                Save-Actor4PartialOutput (Join-Path $ftgsRun 'gaussians.pt')
            }
            $training = @('-m', 'ftgspp.train', $ftgsConfig, $ftgsRun, '--stages', 'train', '--training-mode', 'memory', '--seed', '0')
            if ($RecordVram) {
                $recorder = Join-Path $repo 'utils\record_gpu_memory.py'
                Invoke-Actor4Python -Arguments (@($recorder, '--output', (Get-Actor4VramPath $ftgsRun), '--', $ftgsExe) + $training) -Step 'FTGS++ training'
            } else {
                Invoke-Actor4Python -Interpreter $ftgsExe -Arguments $training -Step 'FTGS++ training'
            }
        } else {
            Write-Host "Reusing trained FTGS++ model: $ftgsRun\gaussians.pt"
        }
        Invoke-Actor4Python -Interpreter $ftgsExe -Arguments @($bakeTool, '--run', $ftgsRun, '--output', $Entry.Run) -Step 'FTGS++ PLY export'
    } finally {
        if (-not $Preview) { Pop-Location }
    }
}

$models = @{
    Dense     = @{ Run = $dense; Group = 'joints_dense'; Split = 'dense'; Ply = 'stage1\track\ckt' }
    DuoGS     = @{ Run = $base; Group = 'duogs'; Ply = 'ckt' }
    A         = @{ Run = $a; Group = 'A'; Config = 'A.yaml' }
    A0        = @{ Run = $a0; Group = 'A0'; Config = 'A0.yaml' }
    DuoGSFull = @{ Run = $fullBase; Group = 'duogs_full'; Ply = 'ckt' }
}
foreach ($sparseLayout in 'ring8', 'ring4', 'arc4') {
    $models[$sparseLayout] = @{
        Run = (Get-Actor4LayoutPaths $sparseLayout).Joints
        Group = "joints_$sparseLayout"
        Split = $sparseLayout
        Ply = 'stage1\track\ckt'
    }
}

$layout = 'dense'
$track = Join-Path $dense 'stage1\track'
if ($Split) {
    $layout = $Split.ToLowerInvariant()
    $paths = Get-Actor4LayoutPaths $layout
    $models.Joints = $models[$layout]
    $track = Join-Path $models.Joints.Run 'stage1\track'
    $archive = Join-Path $models.Joints.Run 'stage1\joints'
    if ($layout -ne 'dense') {
        $models.DuoGS.Run = $paths.DuoGS
        $models.DuoGS.Group = "duogs_$layout"
        $models.A.Run = $paths.A
        $models.A.Group = "A_$layout"
        $models.A0.Run = $paths.A0
        $models.A0.Group = "A0_$layout"
    }
    $models.Ftgspp = @{ Run = $paths.FtgsPly; Input = $paths.FtgsInput; Work = $paths.FtgsWork; Group = "ftgspp_$layout" }
    $layoutModels = @('Joints', 'DuoGS', 'A', 'A0', 'Ftgspp')
    foreach ($name in (@($Model | Where-Object { $_ }) + @($Against | Where-Object { $_ }))) {
        if ($name -notin $layoutModels) { throw "With -Split, choose a model from: $($layoutModels -join ', ')." }
    }
    if (-not $Model -and $Task -ne 'Compare') {
        $Model = @('DuoGS', 'A')
        if ($layout -eq 'dense') { $Model += 'A0' }
        $Model += 'Ftgspp'
        if ($Task -eq 'Train') { $Model = @('Joints') + $Model }
    }
    if ($Task -eq 'Train' -and 'Joints' -in $Model) {
        $Model = @('Joints') + @($Model | Where-Object { $_ -ne 'Joints' })
    }
} elseif ('Ftgspp' -in $Model -or 'Joints' -in $Model -or $Against -in @('Ftgspp', 'Joints')) {
    throw 'Ftgspp and Joints require -Split.'
}

if ($Task -in @('Train', 'Evaluate', 'Compare') -and -not $Model) { throw "$Task requires -Model." }
if ($Task -eq 'Compare' -and -not $Against) { throw 'Compare requires -Against.' }
if ($Task -eq 'Train' -and -not $Foreground -and -not $Preview) {
    Start-Actor4BackgroundTrain $PSBoundParameters $PSCommandPath
    return
}
if ($Task -in @('Report', 'Train')) {
    # Reports and output checks use only the Python standard library.
    $systemPython = Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike '*\Microsoft\WindowsApps\*' } |
        Select-Object -First 1
    $statusPython = $py
    if ($systemPython) { $statusPython = $systemPython.Source }
    if ($Task -eq 'Report') { $py = $statusPython }
}
if ($Task -ne 'Train' -and -not $Preview -and -not (Test-Path -LiteralPath $py -PathType Leaf)) {
    throw "Python environment not found at $py"
}

function Assert-Actor4TrainingReady([string[]]$Pending) {
    if (-not $Pending) { return }
    if (-not (Test-Path -LiteralPath $py -PathType Leaf)) { throw "Python environment not found at $py" }
    if ('Joints' -notin $Pending -and $Split -and
        ('DuoGS' -in $Pending -or 'A' -in $Pending -or 'A0' -in $Pending)) {
        $jointState = $states.Joints
        if (-not $jointState) { $jointState = Get-Actor4TrainingStatus 'Joints' $models.Joints $layout }
        if (('DuoGS' -in $Pending -and -not $jointState.ply_ready) -or
            (('A' -in $Pending -or 'A0' -in $Pending) -and -not $jointState.archive_ready)) {
            throw 'Missing shared Joints output. Include Joints in -Model or finish it first.'
        }
    }
    if ('Ftgspp' -in $Pending) {
        if (-not (Test-Path -LiteralPath (Join-Path $ftgsRoot 'scripts\convert_dualgs.py') -PathType Leaf)) {
            throw "FTGS++ checkout not found at $ftgsRoot. Set -FtgsRepo."
        }
        if (-not (Test-Path -LiteralPath $ftgsExe -PathType Leaf)) {
            throw "FTGS++ Python not found at $ftgsExe. Set -FtgsPython to the configured Windows Python executable."
        }
        Push-Location -LiteralPath $ftgsRoot
        try {
            Invoke-Actor4Python -Interpreter $ftgsExe -Step 'FTGS++ environment check' -Arguments @(
                '-P', '-c', "import torch, pycolmap, plyfile, romatch, ftgspp.train; assert torch.cuda.is_available(), 'CUDA is unavailable'"
            )
        } finally {
            Pop-Location
        }
    }
}

Push-Location -LiteralPath $repo
$trainLock = $null
try {
    if ($Task -eq 'Prepare') {
        $command = @($tool, 'prepare', '--source', $inputData, '--output', $data)
        if ($CopyImages) { $command += '--copy' }
        Invoke-Actor4Python $command
        return
    }
    if ($Task -eq 'Report') {
        Invoke-Actor4Python -Arguments @($tool, 'report', '--score-root', $scores)
        return
    }

    $states = @{}
    if ($Task -eq 'Train' -and -not $Preview) {
        if (-not (Test-Path -LiteralPath $statusPython -PathType Leaf)) {
            throw "Python not found for training output checks: $statusPython"
        }
        [void][IO.Directory]::CreateDirectory($runs)
        try {
            $trainLock = [IO.File]::Open((Join-Path $runs '.actor4-train.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
        } catch [IO.IOException] {
            throw "Unable to lock $runs. Check for another Actor4 training batch and the run directory permissions."
        }
        foreach ($name in $Model) {
            $states[$name] = Get-Actor4TrainingStatus $name $models[$name] $layout
        }
        $pending = @($Model | Where-Object { -not $states[$_].complete })
        Assert-Actor4TrainingReady $pending
    }

    foreach ($name in $Model) {
        $entry = $models[$name]
        $source = Join-Path $data $layout
        $score = Join-Path $scores $entry.Group
        switch ($Task) {
            'Train' {
                $state = $states[$name]
                if ($state.complete) {
                    Write-Host "Skipping completed $name ($($entry.Run))"
                    continue
                }
                Write-Host "Training $name ($($entry.Run))"
                if ($name -eq 'Ftgspp') {
                    Invoke-Actor4FtgsTraining $entry $layout $state
                } else {
                    if (-not $Preview -and -not $state.resume) { Save-Actor4PartialOutput $entry.Run }
                    if ($entry.Split) {
                        $config = Join-Path $data 'A.yaml'
                        $source = Join-Path $data $entry.Split
                        $command = @('-m', 'DualRep_Dual.train', '--config', $config, '-s', $source,
                            '-m', $entry.Run, '--stage', 'stage1')
                    } elseif ($entry.Config) {
                        $config = Join-Path $data $entry.Config
                        $command = @('-m', 'DualRep_Dual.train', '--config', $config, '-s', $source,
                            '-m', $entry.Run, '--stage', 'stage2', '--joints', $archive)
                    } else {
                        $command = @((Join-Path $repo 'train.py'), '-s', $source, '-m', $entry.Run, '--frame_st', '74',
                            '--frame_ed', '116', '--frame_step', '1', '--resolution', '2',
                            '--data_device', 'cpu', '--test_iterations', '-1')
                        if ($name -eq 'DuoGS') {
                            $command += @('--training_mode', '2', '--motion_folder', $track)
                        } else {
                            $command += @('--training_mode', '0')
                        }
                    }
                    if ($state.resume) {
                        Write-Host "Resuming $name from $($state.resume)"
                        $command += @('--resume', $state.resume)
                    }
                    if ($RecordVram) {
                        $recorder = Join-Path $repo 'utils\record_gpu_memory.py'
                        $command = @($recorder, '--output', (Get-Actor4VramPath $entry.Run), '--', $py) + $command
                    }
                    Invoke-Actor4Python -Arguments $command -Step "Training $name"
                }
                if (-not $Preview -and -not (Get-Actor4TrainingStatus $name $entry $layout).complete) {
                    throw "$name exited successfully but its expected output is incomplete: $($entry.Run)"
                }
            }
            'Evaluate' {
                $command = @($tool, 'evaluate', '--source', (Join-Path $data 'heldout'), '--output', $score)
                if ($name -eq 'Ftgspp') {
                    $command += @('--ply', $entry.Run)
                } elseif ($entry.Ply) {
                    $command += @('--ply', (Join-Path $entry.Run $entry.Ply))
                } else {
                    $checkpoint = Join-Path $entry.Run 'stage2\checkpoints\step_030000.pt'
                    $command += @('--checkpoint', $checkpoint, '--joints', $archive)
                }
                if (-not $SkipLpips -and -not $entry.Split) { $command += '--lpips' }
                Invoke-Actor4Python $command
            }
            'Compare' {
                $baseline = Join-Path $scores ($models[$Against].Group)
                Invoke-Actor4Python -Arguments @($tool, 'compare', '--baseline', $baseline, '--run', $score)
            }
        }
    }
} finally {
    if ($trainLock) { $trainLock.Dispose() }
    Pop-Location
}

