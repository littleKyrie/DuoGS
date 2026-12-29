"""Local native FTGS++ baseline with a remapped four-camera-only dataset."""
import argparse
import json
import os
import subprocess
import sys
import tomllib
import copy
import time
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from DualRep_Dual.utils.io import PROJECT_ROOT,atomic_json,file_hash
from DualRep_Dual.v3.dataset import N3_NAMES,SCENES,link,verify_train,require_current_initialization
from DualRep_Dual.v3.identity import code_identity


def merged_template(path,visited=()):
    path=path.resolve()
    if path in visited:raise ValueError("Cyclic FTGS config inheritance")
    obj=tomllib.loads(path.read_text("utf8"))
    parent=obj.pop("extends",None)
    base=merged_template(path.parent/parent,visited+(path,)) if parent else {}
    def update(a,b):
        for k,v in b.items():
            if isinstance(v,dict) and isinstance(a.get(k),dict):update(a[k],v)
            else:a[k]=copy.deepcopy(v)
        return a
    return update(base,obj)


def toml_text(data):
    def value(v):
        if isinstance(v,str):return json.dumps(v,ensure_ascii=True)
        if isinstance(v,bool):return str(v).lower()
        if isinstance(v,list):return "["+", ".join(value(x) for x in v)+"]"
        if isinstance(v,(float,int)):return repr(v)
        raise ValueError("Unsupported template value")
    lines=[]
    def emit(d,prefix=()):
        if prefix:lines.append("["+".".join(prefix)+"]")
        for k,v in d.items():
            if not isinstance(v,dict):lines.append(k+" = "+value(v))
        for k,v in d.items():
            if isinstance(v,dict):emit(v,prefix+(k,))
    emit(data)
    return "\n".join(lines)+"\n"


def native_config(repo,scene,run,steps=30000):
    template=repo/"configs/dynerf/ftgspp"/(("cook_spinach" if scene=="Cook50" else "flame_steak")+".toml")
    c=merged_template(template)
    c["data"].update(extracted_path=str(run/"images"),colmap_path=str(run/"colmap"),memmap_path=str(run/"memmap"),
            video_path=str(run/"images"),calibration_path=str(run/"colmap"),scale=1.,frames=dict(start=0,stop=50),train_cameras=[0,1,2,3],
            eval_cameras=[],masked_foreground=False,background_color=[0.,0.,0.])
    c["data"].pop("llffhold",None)
    c["init"].update(points_path=str(run/"points"),temporal_flow_path=str(run/"flow"),num_gaussians=120000)
    c["train"].update(color_correction=False,iterations=steps,eval_every=0)
    return c


def validate_native(repo,py,cfg,steps=30000):
    code="""from ftgspp.utils import Config
import sys,json
c=Config.load(sys.argv[1])
assert c.data.fps==30 and c.data.scale==1 and c.data.frames.start==0 and c.data.frames.stop==50
assert c.data.train_cameras==[0,1,2,3] and c.data.eval_cameras==[] and c.data.llffhold is None
assert not c.data.masked_foreground and not c.train.color_correction and c.train.eval_every==0 and c.train.iterations==int(sys.argv[2])
assert c.init.num_gaussians==120000 and c.init.temporal_motion_adapted
print('native FTGS flattened config OK')"""
    return subprocess.run([str(py),"-B","-c",code,str(cfg),str(steps)],cwd=repo,check=True)


def recipe_fingerprint(repo,scene):
    c=native_config(repo,scene,Path("V3_EXTERNAL_LOGICAL_ROOT"))
    return hashlib.sha256(toml_text(c).encode()).hexdigest()


def native_steps(log,steps):
    import re
    matches=re.findall(r"V3_NATIVE_STEP\s+(\d+)\s+([0-9.]+)",log.read_text(errors="replace"))
    values=[(int(i),float(t)) for i,t in matches]
    if (len(values)!=steps or [i for i,t in values]!=list(range(values[0][0],values[0][0]+steps))
            or any(not np.isfinite(t) for i,t in values) or any(a[1]>=b[1] for a,b in zip(values,values[1:]))):
        raise ValueError("Incomplete native iteration timing trace")
    return values


def native_training_log(path,steps):
    import re,ast
    log=path.read_text(errors="replace")
    rows=re.findall(r"Iteration (\d+) frame=(\d+) cameras=(\[[^\]]*\]) loss=([^\s]+)",log)
    if len(rows)!=steps:raise ValueError("Incomplete native training log")
    for i,f,cs,loss in rows:
        cameras=ast.literal_eval(cs)
        if int(f) not in range(50) or not cameras or not set(cameras)<=set(range(4)) or not np.isfinite(float(loss)):
            raise ValueError("Invalid native sample/loss")
    if re.search(r"(?:Checkpoint|Iteration) \d+ PSNR",log):raise ValueError("Native selection-time evaluation not allowed")
    return rows


def verify_external(q,repo,scene,root,gpu,revision):
    if repo is None:raise ValueError("Explicit native FTGS checkout required")
    repo=repo.resolve()
    run=Path(q["probe_run"]);manifest=run/"external_manifest.json"
    if file_hash(manifest)!=q["probe_manifest_sha"]:raise ValueError("External probe manifest changed")
    m=json.loads(manifest.read_text())
    prepared=verify_train(root/SCENES[scene]/"prepare");require_current_initialization(prepared)
    if (m["scene"]!=scene or m["seed"]!=17 or m["host"]!="B" or m["gpu"]!=gpu or m["revision"]!=revision or
            not m["diagnostic_only"] or m["step"]!=1000 or m["placement_fingerprint"]!=prepared["placement_fingerprint"]
            or m['v3_code_sha']!=code_identity() or m['native_source_sha']!=source_identity(repo) or m['native_recipe_sha']!=recipe_fingerprint(repo,scene)
            or m["camera_mapping"]!={str(i):n for i,n in enumerate(N3_NAMES)} or m["endpoint_selection"]!="fixed_final" or m["color_correction"]):
        raise ValueError("External native calibration identity mismatch")
    if q.get("allow_native_stop_on_failure") is not True:raise ValueError("Native external training has no exact recovery; explicit stop-on-failure approval required")
    if file_hash(run/"gaussians.pt")!=m["checkpoint_sha"] or file_hash(run/"config.toml")!=m["fixed_config_sha"] or file_hash(run/"external.toml")!=m["config_sha"]:
        raise ValueError("Native checkpoint/config changed")
    cfg=tomllib.loads((run/"external.toml").read_text())
    if cfg!=native_config(repo,scene,run,1000):raise ValueError("Native probe config differs from controlled recipe")
    if set(m["files"])!={str(f) for f in range(50)}:raise ValueError("External probe export incomplete")
    for f,h in m["files"].items():
        if file_hash(run/"ply"/f"point_cloud_{f}.ply")!=h or m["ply_counts"][f]!=120000:raise ValueError("Native export incomplete/modified")
    for record in m["native_logs"]:
        if file_hash(run/record["file"])!=record["sha256"]:raise ValueError("External native log changed")
    if file_hash(run/'train.log')!=m['train_log_sha']:raise ValueError('Native raw sample trace changed')
    native_training_log(run/'train.log',1000)
    timed=native_steps(run/'native_4.log',1000)
    sec=(timed[-1][1]-timed[499][1])/500
    startup=sum(m["stage_seconds"][i] for i in (0,1,2,3,5))/3600
    if not np.isfinite(sec) or sec<=0 or not np.isfinite(startup) or startup<0:raise ValueError("Invalid native calibration cost")
    return 30000*sec/3600+startup


def source_identity(repo):
    files=[p for path in ('ftgspp','configs') for p in (repo/path).rglob('*') if p.is_file() and p.suffix in ('.py','.toml') and '__pycache__' not in p.parts]
    return hashlib.sha256(json.dumps({p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(files)},sort_keys=True).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument("scene",choices=("Cook50","Flame50"));p.add_argument("repo",type=Path)
    p.add_argument('prepare',type=Path);p.add_argument('run',type=Path);p.add_argument('--execute',action='store_true');p.add_argument('--validate-config',action='store_true');p.add_argument('--probe',action='store_true',help='Explicit 1000-update native timing/export diagnostic, not a formal output');p.add_argument('--revision',default=os.environ.get('DUALREP_V3_REVISION',''))
    a=p.parse_args();repo=a.repo.resolve();run=a.run.resolve();seed=17
    if a.validate_config:
        import tempfile
        with tempfile.TemporaryDirectory(prefix='v3_ftgs_cfg_') as tmp:
            cfg=Path(tmp)/'config.toml';cfg.write_text(toml_text(native_config(repo,a.scene,Path(tmp))),encoding='utf8')
            validate_native(repo,repo/('.venv/Scripts/python.exe' if os.name=='nt' else '.venv/bin/python'),cfg)
        return
    if not a.execute and not a.probe:
        print("prep -> training-only RoMa points -> training-only UFM -> init -> memory trainer 30k (eval_every=0) -> fixed endpoint PLY");return
    steps=1000 if a.probe else 30000
    if not a.revision or len(a.revision)!=40:raise ValueError('Bind native run to the reviewed V3 code revision')
    if a.probe and run.name=='FTGS':raise ValueError('Probe must be a separate diagnostic output')
    if a.execute and not a.probe and os.environ.get('DUALREP_V3_EXPECTED_NATIVE_SOURCE')!=source_identity(repo):raise ValueError('Native checkout lacks the verified fixed admission fingerprint')
    if any(x.name!='logs' for x in run.iterdir()) if run.exists() else False:raise FileExistsError("External native resume not validated; do not overwrite")
    seal=verify_train(a.prepare);require_current_initialization(seal);scene=a.scene
    if seal["scene"]!=scene:raise ValueError("Scene mismatch")
    run.mkdir(parents=True,exist_ok=True); images=run/"images";col=run/"colmap";col.mkdir()
    transforms=json.loads((a.prepare/"train/transforms.json").read_text())["frames"]
    cams=[];ims=[];mapping={}
    for i,n in enumerate(N3_NAMES):
        frame=next(f for f in transforms if f["file_path"]==n+".png")
        w2c=np.linalg.inv(np.asarray(frame["transform_matrix"])@np.diag([1,-1,-1,1]))
        x,y,z,w=Rotation.from_matrix(w2c[:3,:3]).as_quat()
        mapping[str(i)]=n
        name=f"c{i:03d}-f000000.png"
        cams.append(f"{i+1} PINHOLE 1352 1014 {frame['fl_x']} {frame['fl_y']} 676 507")
        ims.extend([" ".join(map(str,[i+1,w,x,y,z,*w2c[:3,3],i+1,name])),""])
        for f in range(50):link(a.prepare/"train"/str(f)/(n+".png"),images/f"c{i:03d}-f{f:06d}.png")
    for name,lines in (("images",ims),("cameras",cams),("points3D",[])):
        (col/(name+".txt")).write_text("\n".join(lines)+"\n")
    cfg=run/'external.toml';cfg.write_text(toml_text(native_config(repo,scene,run,steps)),encoding='utf8')
    py=repo/(".venv/Scripts/python.exe" if os.name=="nt" else ".venv/bin/python")
    validate_native(repo,py,cfg,steps)
    export=PROJECT_ROOT/"plans/DualRep_Dual/experiments_v1/scripts/export_ftgspp_ply.py"
    program=[["-m","ftgspp.data.prep",cfg],["-m","ftgspp.init.points",cfg],["-m","ftgspp.data.flow",cfg],["-m","ftgspp.init",cfg,run],
             ["-m","ftgspp.train",cfg,run,"--seed",str(seed),"--stages","train","--training-mode","memory","--eval-every","0"],
             [export,"--run",run,"--output",run/"ply","--device","cuda:0"]]
    manifest=dict(scene=scene,seed=seed,method="FTGS++",camera_mapping=mapping,train_seal=seal['sha256'],placement_fingerprint=seal['placement_fingerprint'],config_sha=file_hash(cfg),host='B',gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),arm='FTGS',
        software=subprocess.check_output(["git","-c","safe.directory="+repo.as_posix(),"-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
        commands=[[str(i) for i in cmd] for cmd in program],color_correction=False,endpoint_selection='fixed_final',native_source_sha=source_identity(repo),v3_code_sha=code_identity(),native_recipe_sha=recipe_fingerprint(repo,scene),revision=a.revision,requested_steps=steps,diagnostic_only=a.probe)
    atomic_json(run/"external_plan.json",manifest)
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    # Third-party entrypoints must not download missing weights. Execute as a private subprocess.
    launcher=("import sys,runpy,socket,torch;deny=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('offline weights required'));"
              "socket.socket.connect=deny;torch.hub.download_url_to_file=deny;mod=sys.argv.pop(1);"
              "runpy.run_module(mod,run_name='__main__',alter_sys=True)")
    # Record completed iteration timestamps from the native logger, after the native step's loss synchronization.
    head,_,tail=launcher.partition("runpy.run_module")
    timed_launcher=head+"\n"+("""import logging
orig=logging.Logger.info
def info(self,msg,*a,**k):
    orig(self,msg,*a,**k)
    if self.name=="ftgspp.train" and str(msg).startswith("Iteration %05d frame="):
        print("V3_NATIVE_STEP",a[0],__import__("time").perf_counter(),flush=True)
logging.Logger.info=info
""")+"runpy.run_module"+tail
    compile(timed_launcher,'native timing launcher','exec')
    durations=[];logs=[]
    for i,cmd in enumerate(program):
        sub=[str(py),'-c',timed_launcher if i==4 else launcher,*cmd[1:]] if cmd[0]=='-m' else [str(py),*cmd]
        log=run/f'native_{i}.log';started=time.monotonic()
        with log.open('x',encoding='utf8') as f:subprocess.run(sub,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        durations.append(time.monotonic()-started);logs.append(dict(file=log.name,sha256=file_hash(log)))
    from DualRep_Dual.utils.io import read_gaussian_ply
    files={};counts={}
    for f in range(50):
        path=run/'ply'/f'point_cloud_{f}.ply';g=read_gaussian_ply(path)
        files[str(f)]=file_hash(path);counts[str(f)]=len(g.xyz)
    steps_observed=native_steps(run/'native_4.log',steps)
    native_training_log(run/'train.log',steps)
    atomic_json(run/'external_manifest.json',dict(**manifest,files=files,ply_counts=counts,step=steps,checkpoint_sha=file_hash(run/'gaussians.pt'),fixed_config_sha=file_hash(run/'config.toml'),native_logs=logs,train_log_sha=file_hash(run/'train.log'),stage_seconds=durations,first_iteration=steps_observed[0][0],last_iteration=steps_observed[-1][0],recovery_policy='native full optimizer resume not supported; stop on interruption; no implicit restart'))


if __name__=="__main__":main()
