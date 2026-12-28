# Run from the DuoGS root on the original 5090D. Default is plan/preview only.
# -Start launches a NEW queue. -Fresh explicitly rebuilds all 13 tasks.
# A Windows build update automatically reuses verified prepare and Motion
# outputs only. Both warmups and fields are built in the new environment.
[CmdletBinding()]
param(
    [switch]$Start,
    [switch]$Fresh,
    [string]$PreviousId = 'actor4-5090D-6060b1a5998c443da3a50c4827d4e074',
    [string]$Runs = 'E:\3dgs-exp\DualRep-V2-runs'
)
$ErrorActionPreference = 'Stop'
if ($PreviousId -notmatch '^actor4-5090D-[0-9a-f]{32}$') { throw 'Check PreviousId' }
$py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
$s = (Resolve-Path -LiteralPath '.\plans\DualRep_Dual\experiments_v2\scripts').Path
$previous = Join-Path $Runs $PreviousId
$status = Join-Path $previous "state\$PreviousId\experiment_status.json"
$last = Get-Content -LiteralPath $status -Encoding UTF8 -Raw | ConvertFrom-Json
if ($last.queue_id -ne $PreviousId) { throw 'Wrong queue' }
if ($Start) {
    $boot = (Get-CimInstance -ClassName Win32_OperatingSystem).LastBootUpTime
    $started = [DateTimeOffset]::Parse([string]$last.tasks.'bind-G-A'.start).LocalDateTime
    if ($boot -le $started) { throw 'Cannot confirm reboot after bind-G-A. Inspect old processes first.' }
    $live = Get-CimInstance -ClassName Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match '(v2_queue|v2|actor4_eval)\.py\b' }
    if ($live) { throw 'A V2 process is already running. Do not start twice.' }
}
$qid = 'actor4-5090D-' + [guid]::NewGuid().ToString('N')
$dest = Join-Path $Runs $qid
$mode = if ($Fresh) { 'fresh' } else { 'auto' }
Write-Host "Mode: $mode   New directory: $dest"
$planner = @'
import argparse, copy, re, sys
from pathlib import Path
scripts, old, dest = map(Path, sys.argv[1:4])
sys.path.insert(0, str(scripts))
import actor4_plan, v2_queue as q
from DualRep_Dual.v2.inputs import dump, provenance
from DualRep_Dual.v2.training import environment
from actor4_eval import optional_lpips

parents = ['prepare','motion-G','motion-D','bind-G-warm','bind-G-field']
remaining = ['bind-G-A','bind-D-warm','bind-D-field','bind-D-A',
             'score-bind-G-A','score-bind-D-A','score-motion-G','score-motion-D']
def windows_build_changed(before, after):
    # platform.platform() includes the Windows build, even for frozen files.
    pattern = r'(Windows-[^-]+-\d+\.\d+\.)(\d+)(-.*)?'
    a, b = re.fullmatch(pattern,before), re.fullmatch(pattern,after)
    return bool(a and b and a[1]==b[1] and a[3]==b[3] and a[2]!=b[2])

def check_build_change(before, after, label):
    # Compare the real, unmodified provenance of the frozen inputs.
    changed = sorted(k for k in before.keys() | after.keys()
                     if k not in before or k not in after or before[k] != after[k])
    q.require(changed == ['platform'] and
              windows_build_changed(before['platform'], after['platform']),
              f'{label}: expected only a Windows build change, got changed keys {changed}, '
              f'platform {before.get("platform")} -> {after.get("platform")}')

def check_receipt(name, row, context, outputs, rebuild):
    recorded, receipt = row['context'], row['receipt']
    q.require(receipt['signature'] == q.seal(dict(context=recorded, outputs=receipt['outputs'])),
              'Stored receipt signature mismatch: '+name)
    q.require(outputs == receipt['outputs'], 'Output tree changed: '+name)
    for key in recorded.keys() | context.keys():
        if key != 'env':
            q.require(key in recorded and key in context and recorded[key] == context[key],
                      f'{name}: changed {key}')
    if rebuild:
        check_build_change(recorded['env'], context['env'], name)
    else:
        q.require(recorded == context, f'{name}: environment mismatch. '
                  f'Platform {recorded["env"]["platform"]} -> {context["env"]["platform"]}')

def rebase(task, roots):
    """Repoint only outputs and CLI paths inside explicitly mapped trees."""
    task = copy.deepcopy(task)
    def swap(value):
        for src, dst in roots.items():
            if value == src or value.startswith(src + '\\'):
                return dst + value[len(src):]
        return value
    for key in ('argv','artifacts','outputs'):
        task[key] = [swap(v) for v in task[key]]
    for record in task['inputs']:
        record['path'] = swap(record['path'])
    return task

def recover(template, original, journal, target, state, rebuild=False):
    by_id = q.validate(original, old/'plan.json', None)
    new = q.validate(template, dest/'template.json', None)
    q.require(journal['queue_id']==old.name and original['sha256']==journal['plan_sha256']
              and journal['profile']==original['profile']=='development'
              and set(journal['selection'])==set(parents+remaining), 'Wrong prior selection or plan')
    rows = journal['tasks']
    q.require(rows['bind-G-A']['status'] in ('running','interrupted')
              and all(rows[i]['status']=='pending' for i in remaining[1:]),
              'Prior progress differs. Inspect before retrying.')
    moved = {str(dest/'outputs'):str(old/'outputs')}
    for name in parents+remaining:
        q.require(rebase(new[name], moved)==by_id[name], 'Recipe or file changed: '+name)
    verified, roots = {}, {}
    imported = parents[:3] if rebuild else parents
    scheduled = parents[len(imported):] + remaining
    if rebuild:
        print('New OS build. Rebuilding G warmup and field. No old Skins state imported.')
        code, env = provenance(), environment()
    for name in imported:
        row, task = rows[name], by_id[name]
        q.require(row['status']=='completed' and row['returncode']==0, 'Incomplete: '+name)
        print('Verifying',name,flush=True)
        context = q.signatures(task,verified)
        outputs = q.outputs(task,first=rebuild)
        check_receipt(name, row, context, outputs, rebuild)
        if rebuild and name.startswith('motion-'):
            # q.outputs(first=True) also checks the signed run, trajectory,
            # delivered frames, graph evidence and training telemetry.
            record = q.read(Path(task['outputs'][0])/'run.json')
            check_build_change(record['code'], code, name+' code')
            q.require(record['env']==env, 'GPU, torch or CUDA extension mismatch: '+name)
        verified[name] = row['receipt']
        roots[new[name]['outputs'][0]] = task['outputs'][0]
    if not rebuild:
        warm = q.read(old/'outputs/bind-G-warm/run.json')
        q.require(warm['code']==provenance() and warm['env']==environment(),
                  'Git, Python, OS, GPU or extensions differ from G warmup')
    # External inputs are pinned to the original verified tree digests.
    # The old journal, lock, checkpoint and receipts are never modified or cloned.
    tasks=[]
    for name in scheduled:
        task = rebase(new[name], roots)
        task['deps'] = [d for d in task['deps'] if d not in verified]
        for rec in task['inputs']:
            if rec.get('from') in verified:
                receipt = verified[rec.pop('from')]
                rec['sha256'] = receipt['outputs'][rec['path']]
        for val in task['argv'] + [r['path'] for r in task['inputs']]:
            if Path(val).is_relative_to(old):
                q.require(any(Path(val).is_relative_to(root) for root in roots.values()),
                          'Unexpected old input: '+val)
        tasks.append(task)
    plan = dict(version=1,profile='development',tasks=tasks,
                protected_roots=list(original['protected_roots'])+[str(old)])
    plan['sha256'] = q.seal(plan)
    q.validate(plan,target,state)
    return plan

def main():
    jpath=old/'state'/old.name/'experiment_status.json'
    journal=q.read(jpath)
    q.require(set(journal['selection'])==set(parents+remaining) and
              journal['tasks']['bind-G-A']['status'] in ('running','interrupted') and
              all(journal['tasks'][i]['status']=='pending' for i in remaining[1:]),
              'Expected the interrupted 13-task G/D queue. Inspect current progress.')
    q.require(not dest.exists(),'Need a fresh directory')
    env=environment()
    print('GPU:',env['gpu'],flush=True)
    q.require('5090' in env['gpu'],'Run on the 5090D host')
    optional_lpips('cpu')
    source=Path('output/DualRep_Dual/actor4_bass_v1_074_115/gap2_roma_init/ring4')
    target=dest/'plan.json'
    fresh=sys.argv[4]=='fresh'
    template=target if fresh else dest/'template.json'
    actor4_plan.create(argparse.Namespace(source=source,eval_source=None,seed=17,
        profile='development',python=Path(sys.executable),out_root=dest/'outputs',plan_file=template))
    if not fresh:
        original=q.read(old/'plan.json')
        before=journal['tasks']['prepare']['context']['env']['platform']
        after=q.env_info()['platform']
        rebuild=windows_build_changed(before,after)
        if before!=after:
            print('Platform:',before,'->',after,flush=True)
        plan=recover(q.read(template),original,journal,target,dest/'state',rebuild=rebuild)
        dump(target,plan)
        imported = parents[:3] if rebuild else parents
        dump(dest/'source.json',dict(previous=str(old),plan_sha256=original['sha256'],
              mode='rebuild-warmup' if rebuild else 'reuse',previous_platform=before,
              current_platform=after,rebuilt_g_warmup=rebuild,
              verified={name:journal['tasks'][name]['receipt']['signature'] for name in imported},
              interrupted_run=journal['tasks']['bind-G-A']['run_id'],restart_step=1 if rebuild else 501))
    print('Plan ready:',target)
if __name__=='__main__':
    main()
'@
$planner | & $py -B - $s $previous $dest $mode
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. No training started. Review the error above.' }
$only = 'score-bind-G-A,score-bind-D-A,score-motion-G,score-motion-D'
$runArgs = @('--plan', "$dest\plan.json", '--state-root', "$dest\state",
    '--queue-id', $qid, '--only', $only, '--with-deps')
$preview = & $py -B "$s\v2_queue.py" @runArgs --dry-run
if ($LASTEXITCODE -ne 0) { throw 'Queue preview failed' }
$selected = @($preview | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object selected)
$selected | Select-Object id, deps | Format-Table -AutoSize
$rebuilt = $false
if (!$Fresh) {
    $rebuilt = (Get-Content -LiteralPath "$dest\source.json" -Raw -Encoding UTF8 | ConvertFrom-Json).rebuilt_g_warmup
}
$expected = if ($Fresh) { 13 } elseif ($rebuilt) { 10 } else { 8 }
if ($selected.Count -ne $expected) { throw 'Unexpected task selection' }
if ($rebuilt -and $selected[0].id -ne 'bind-G-warm') { throw 'Expected G warmup first' }
if (!$Start) { Write-Host 'Preview only. Run again with -Start to recheck and launch a new queue.'; return }
Write-Host "Starting $expected tasks. Status: $dest\state\$qid\experiment_status.json"
& $py -B "$s\v2_queue.py" @runArgs
if ($LASTEXITCODE -ne 0) { throw "Queue failed. Inspect $dest\state\$qid" }
Write-Host "Queue completed: $dest"
