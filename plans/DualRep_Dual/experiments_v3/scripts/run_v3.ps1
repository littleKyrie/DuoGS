param([ValidateSet('L','W','B')][string]$Machine='B',[switch]$Execute,[string]$Revision,[string]$Admission,[string[]]$Gpu,[string[]]$Units,[string[]]$FallbackUnits,[string]$ExternalRepo,[switch]$StandaloneC)
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
$common=(git -c "safe.directory=$($root.Replace('\','/'))" -C $root rev-parse --path-format=absolute --git-common-dir)
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
$py=Join-Path (Split-Path $common -Parent) '.venv/Scripts/python.exe'
Push-Location $root
try {
  $env:OMP_NUM_THREADS='2';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='2';$env:PYTHONDONTWRITEBYTECODE='1'
  $argv3=@('-B',(Join-Path $PSScriptRoot 'run_v3.py'),'--host',$Machine)
  if($StandaloneC){$argv3+='--standalone-c'}
  if($Revision){$argv3+=@('--revision',$Revision)}
  if($Admission){$argv3+=@('--admission',$Admission)}
  if($Gpu){$argv3+=@('--gpus')+$Gpu}
  if($Units){$argv3+=@('--units')+$Units}
  if($FallbackUnits){$argv3+=@('--fallback-units')+$FallbackUnits}
  if($ExternalRepo){$argv3+=@('--external-repo',$ExternalRepo)}
  if($Execute){$argv3+='--execute'}
  & $py @argv3
  $exitCode=$LASTEXITCODE
}finally{Pop-Location}
exit $exitCode
