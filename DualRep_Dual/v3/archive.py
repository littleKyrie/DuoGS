"""Deterministic host transport inventory and verified, non-overwriting import."""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path,PurePosixPath

from DualRep_Dual.utils.io import file_hash,object_hash,atomic_json
from DualRep_Dual.v3.dataset import SCENES,verify_train
from DualRep_Dual.v3.identity import read_receipt


def package(root,scene,seed,arms,target,host):
    if "C" in arms:
        raise ValueError("Use pack-host W for the independent foreground archive")
    base=root/SCENES[scene]/f"seed_{seed}"
    members=set()
    def add(p):
        if not p.is_file() or p.is_symlink() or root.resolve() not in p.resolve().parents:raise ValueError("Missing/unsafe archive member: "+str(p))
        members.add(p)
    parent=base/"joints/stage1/joints"
    parent_hash=file_hash(parent/"index.json")
    index=json.loads((parent/"index.json").read_text())
    add(parent/"index.json")
    for r in index["frames"]:
        path=parent/r["file"]
        if file_hash(path)!=r["sha256"]:raise ValueError("Corrupt parent shard")
        add(path)
    warm=base/'warmup/stage2/checkpoints/step_000500.pt';add(warm);add(warm.with_suffix('.json'));read_receipt(warm);wsha=file_hash(warm)
    for branch in [base/"joints",base/"warmup",*(base/"skins"/arm for arm in arms)]:
        conf=branch/'config_resolved.yaml';m=branch/'run_manifest.json';add(conf);add(m);meta=json.loads(m.read_text())
        if branch.parent.name=='skins':
            status=root/'status'/f'{host}_{scene}_{seed}_{branch.name.replace("T_psd","Tpsd")}.json'
            if status.is_file():add(status)
        if meta["host"]!=host or meta["config_sha256"]!=file_hash(conf):raise ValueError("Run identity mismatch")
        if branch!=base/"joints" and meta["parent_joints"]!=parent_hash:raise ValueError("Parent mismatch")
        if (branch/'failure.json').is_file():add(branch/'failure.json')
        if branch.parent.name=='skins':
            if meta["warmup_sha256"]!=wsha:raise ValueError("Warmup mismatch")
            for step in (15000,30000):
                path=branch/"stage2/checkpoints"/f"step_{step:06d}.pt"
                if path.is_file() or meta['status']=='completed':
                    add(path);add(path.with_suffix('.json'));r=read_receipt(path)
                    if r['step']!=step or r['identity']['arm']!=branch.name or r['identity']['parent_joints']!=parent_hash or r['identity']['warmup_sha256']!=wsha:raise ValueError('Invalid branch endpoint receipt')
            if meta["status"]=="completed" and meta["checkpoint_sha256"]!=file_hash(path):raise ValueError("Endpoint digest mismatch")
        if (branch/'stage2/train_log.jsonl').is_file():add(branch/'stage2/train_log.jsonl')
        for log in (branch/"logs").glob("*"):
            if log.is_file():add(log)
    add(base/"joints/stage1/manifest.json")
    prepare=base.parent/"prepare";verify_train(prepare);add(prepare/"train_seal.json")
    files={p.relative_to(root).as_posix():file_hash(p) for p in sorted(members)}
    manifest=dict(host=host,scene=scene,seed=seed,arms=arms,files=files)
    if target.exists():raise FileExistsError(target)
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(members):z.write(p,p.relative_to(root).as_posix())
        z.writestr("SHA256SUMS.txt","".join(h+"  "+n+"\n" for n,h in files.items()))
        z.writestr("bundle.json",json.dumps(dict(**manifest,sha256=object_hash(manifest))))
    return file_hash(target)


def validate_bundle(bundle):
    import hashlib
    with zipfile.ZipFile(bundle) as z:
        m=json.loads(z.read("bundle.json"));sha=m.pop("sha256");files=m["files"]
        if sha!=object_hash(m) or len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(files)|{"bundle.json","SHA256SUMS.txt"}:
            raise ValueError("Bundle signature mismatch")
        if z.read("SHA256SUMS.txt").decode()!="".join(v+"  "+k+"\n" for k,v in files.items()):
            raise ValueError("Checksum inventory mismatch")
        for name,h in files.items():
            p=PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or ":" in name or "\\" in name:raise ValueError("Unsafe path")
            digest=hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024*1024),b""):digest.update(block)
            if digest.hexdigest()!=h:raise ValueError("Corrupt bundle: "+name)
        return m


def pack_evidence(root,target,host,scene,seed,paths):
    # Separate transfer for external outputs, aborted runs or the replay miniature.
    files={}
    for item in paths:
        p=item.resolve()
        if root not in p.parents or not p.is_file() or p.is_symlink():raise ValueError("Not an explicit local file")
        files[p.relative_to(root).as_posix()]=file_hash(p)
    m=dict(host=host,scene=scene,seed=seed,files=files,kind="evidence_only")
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED) as z:
        for name in files:z.write(root/name,name)
        z.writestr("SHA256SUMS.txt","".join(v+"  "+k+"\n" for k,v in files.items()))
        z.writestr("bundle.json",json.dumps(dict(**m,sha256=object_hash(m))))
    return file_hash(target)


def host_package(root,target,host):
    from DualRep_Dual.v3.inventory import actual_status
    from DualRep_Dual.v3.queue import matrix
    root=root.resolve()
    members=set()
    def include(p,required=False):
        if not p.is_file():
            if required:raise FileNotFoundError(p)
            return
        if p.is_symlink() or root not in p.resolve().parents:raise ValueError("Host archive path escapes root")
        members.add(p)
    def evidence(run):
        for name in ("run_manifest.json","config_resolved.yaml","failure.json","stage1/manifest.json","stage2/train_log.jsonl","external_manifest.json","external_plan.json","config.toml","external.toml","train.log"):
            include(run/name)
        for p in (run/"logs").glob("*"):include(p)
        for p in run.glob("native_*.log"):include(p)
    for row in matrix(host):
        state=actual_status(root,row);include(root/"status"/(row["task_id"]+".json"),True)
        base=root/SCENES[row["scene"]]/f"seed_{row['seed']}"
        if row["arm"] == "C":
            base = base.with_name(base.name + "_C")
            include(base/"joints/split/split.json")
            include(base/"joints/split/background.npz")
        if state["status"]=="not_admitted":continue
        branch=root/"external"/SCENES[row["scene"]]/"FTGS" if row["kind"]=="external" else base/"skins"/row["arm"]
        evidence(branch)
        if row["kind"]=="external":
            if state["status"]=="completed":
                include(branch/"gaussians.pt",True)
                for f in range(50):include(branch/"ply"/f"point_cloud_{f}.ply",True)
            continue
        for run in (base/"joints",base/"warmup"):evidence(run)
        if state["endpoints"]:
            joints=base/"joints/stage1/joints";include(joints/"index.json",True)
            for record in json.loads((joints/"index.json").read_text())["frames"]:include(joints/record["file"],True)
            if row["arm"] != "C":
                include(base/"warmup/stage2/checkpoints/step_000500.pt",True)
                include(base/"warmup/stage2/checkpoints/step_000500.json",True)
            for step in state["endpoints"]:
                path=branch/"stage2/checkpoints"/f"step_{int(step):06d}.pt"
                include(path,True);include(path.with_suffix(".json"),True)
            include(base.parent/"prepare/train_seal.json",True)
    files={p.relative_to(root).as_posix():file_hash(p) for p in sorted(members)}
    m=dict(host=host,kind="complete_host_status_and_artifacts",files=files)
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for k in files:z.write(root/k,k)
        z.writestr("SHA256SUMS.txt","".join(v+"  "+k+"\n" for k,v in files.items()))
        z.writestr("bundle.json",json.dumps(dict(**m,sha256=object_hash(m))))
    return file_hash(target)


def merge_host(bundles,hashes,dest,host):
    if not bundles or len(bundles)!=len(hashes) or dest.exists():raise ValueError("Explicit distinct bundle hashes and fresh output required")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        work=Path(temp)/"merged";work.mkdir()
        merged={};sources=[]
        for path,sha in zip(bundles,hashes):
            if file_hash(path)!=sha:raise ValueError("Transport bundle digest differs")
            manifest=validate_bundle(path)
            if manifest["host"]!=host:raise ValueError("Cannot merge different producer hosts")
            with zipfile.ZipFile(path) as z:
                for name,h in manifest["files"].items():
                    if name in merged:
                        if merged[name]!=h:raise ValueError("Conflicting shared artifact: "+name)
                        continue
                    out=work/PurePosixPath(name);out.parent.mkdir(parents=True,exist_ok=True)
                    if work not in out.resolve().parents:raise ValueError("Unsafe merged path")
                    with z.open(name) as src,out.open("xb") as dst:shutil.copyfileobj(src,dst)
                    if file_hash(out)!=h:raise ValueError("Merged bytes differ")
                    merged[name]=h
            sources.append(dict(sha256=sha,host=host,files=manifest["files"]))
        from DualRep_Dual.v3.inventory import actual_status
        from DualRep_Dual.v3.queue import matrix
        for row in matrix(host):actual_status(work,row)
        m=dict(host=host,kind="merged_host",files=merged,sources=sources)
        atomic_json(work/"bundle.json",dict(**m,sha256=object_hash(m)))
        work.rename(dest)


def unpack(bundle,dest,expected):
    if file_hash(bundle)!=expected or dest.exists():raise ValueError("Wrong bundle SHA or destination already exists")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp=Path(temp)/"content";tmp.mkdir()
        with zipfile.ZipFile(bundle) as z:
            m=json.loads(z.read("bundle.json"));sha=m.pop("sha256");files=m["files"]
            if sha!=object_hash(m) or len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(files)|{"bundle.json","SHA256SUMS.txt"}:
                raise ValueError("Manifest inventory mismatch")
            sums="".join(h+"  "+n+"\n" for n,h in files.items())
            if z.read("SHA256SUMS.txt").decode()!=sums:raise ValueError("Checksum listing mismatch")
            for name,h in files.items():
                n=PurePosixPath(name);p=tmp/n
                if (n.is_absolute() or ".." in n.parts or ":" in name or "\\" in name or tmp not in p.resolve().parents):
                    raise ValueError("Unsafe archive path")
                p.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,p.open("xb") as dst:shutil.copyfileobj(src,dst)
                if file_hash(p)!=h:raise ValueError("Corrupt transport")
            atomic_json(tmp/"bundle.json",dict(**m,sha256=sha))
        tmp.rename(dest)


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="action",required=True)
    b=s.add_parser("pack");b.add_argument("root",type=Path);b.add_argument("scene",choices=SCENES);b.add_argument("seed",type=int)
    b.add_argument("target",type=Path);b.add_argument("--arms",nargs="+",required=True);b.add_argument("--host",choices="LWB",required=True)
    e=s.add_parser('evidence');e.add_argument('root',type=Path);e.add_argument('target',type=Path);e.add_argument('--host',required=True);e.add_argument('--scene',required=True);e.add_argument('--seed',type=int,required=True);e.add_argument('--files',nargs='+',type=Path,required=True)
    h=s.add_parser('pack-host');h.add_argument('root',type=Path);h.add_argument('host',choices='LWB');h.add_argument('target',type=Path)
    m=s.add_parser('merge-host');m.add_argument('host',choices='LWB');m.add_argument('destination',type=Path);m.add_argument('--bundles',nargs='+',type=Path,required=True);m.add_argument('--sha256',nargs='+',required=True)
    i=s.add_parser("import");i.add_argument("bundle",type=Path);i.add_argument("destination",type=Path);i.add_argument("--sha256",required=True)
    a=p.parse_args()
    if a.action=='pack':print(package(a.root.resolve(),a.scene,a.seed,a.arms,a.target,a.host))
    elif a.action=='evidence':print(pack_evidence(a.root.resolve(),a.target,a.host,a.scene,a.seed,a.files))
    elif a.action=='pack-host':print(host_package(a.root,a.target,a.host))
    elif a.action=='merge-host':merge_host(a.bundles,a.sha256,a.destination.resolve(),a.host)
    else:unpack(a.bundle,a.destination.resolve(),a.sha256)


if __name__=="__main__":main()
