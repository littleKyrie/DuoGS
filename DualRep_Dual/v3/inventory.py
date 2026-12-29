"""Collect actual queue/task/endpoint artifacts into a report-only inventory."""
import argparse
import json
from pathlib import Path

from DualRep_Dual.utils.io import file_hash,atomic_json
from DualRep_Dual.v3.identity import read_receipt,stable_run
from DualRep_Dual.v3.dataset import SCENES
from DualRep_Dual.v3.queue import matrix


def run_meta(run,row,arm,rev):
    m=json.loads((run/"run_manifest.json").read_text())
    if (m["scene"]!=row["scene"] or m["host"]!=row["host"] or str(m["seed"])!=row["seed"]
            or m["arm"]!=arm or m["revision"]!=rev or m["config_sha256"]!=file_hash(run/"config_resolved.yaml")):
        raise ValueError("Wrong run producer/config identity")
    return m


def native_endpoints(folder,row,revision,steps):
    meta=run_meta(folder,row,row["arm"],revision);seed=folder.parents[1]
    parent=seed/"joints";joints=parent/"stage1/joints"
    jm=run_meta(parent,row,"joints",revision);parent_hash=file_hash(joints/"index.json")
    if jm["status"]!="completed" or jm["checkpoint_sha256"]!=parent_hash:raise ValueError("Producer parent not complete")
    index=json.loads((joints/'index.json').read_text())
    from DualRep_Dual.v3.dataset import frames
    if [r['frame'] for r in index['frames']]!=list(frames(row['scene'])) or len({r['file'] for r in index['frames']})!=len(index['frames']):raise ValueError('Parent archive incomplete')
    for r in index['frames']:
        path=(joints/r["file"]).resolve()
        if joints.resolve() not in path.parents or file_hash(path)!=r["sha256"]:raise ValueError("Parent shard changed")
    if row["arm"] == "C":
        split = index["metadata"]["joint_training"]["split"]
        if (meta["parent_joints"] != parent_hash or meta.get("warmup_sha256") is not None
                or jm["placement_fingerprint"] != meta["placement_fingerprint"]
                or file_hash(parent/"split/background.npz") != split["files"]["background.npz"]):
            raise ValueError("Invalid C foreground parent or background")
    else:
        warm=seed/"warmup";wm=run_meta(warm,row,"warmup",revision);wpath=warm/"stage2/checkpoints/step_000500.pt"
        w=read_receipt(wpath)
        if (wm["status"]!="completed" or w["step"]!=500 or w["identity"]!=stable_run(wm) or
                wm["checkpoint_sha256"]!=w["checkpoint_sha256"] or wm["parent_joints"]!=parent_hash):
            raise ValueError("Producer warmup not complete")
        if (meta["parent_joints"]!=parent_hash or meta["warmup_sha256"]!=w["checkpoint_sha256"] or
                len({m["placement_fingerprint"] for m in (jm,wm,meta)})!=1):
            raise ValueError("Producer parent/warmup/data identity mismatch")
    out={}
    for step in steps:
        p=folder/"stage2/checkpoints"/f"step_{step:06d}.pt";r=read_receipt(p)
        if r["step"]!=step or r["identity"]!=stable_run(meta):
            raise ValueError("Wrong actual endpoint arm/host/seed/parent/config")
        out[str(step)]=r
    if 30000 in steps and (meta["status"]!="completed" or meta["checkpoint_sha256"]!=out["30000"]["checkpoint_sha256"]):
        raise ValueError("30k terminal state differs from completed manifest")
    return out


def external_endpoint(folder,row,revision):
    path=folder/"external_manifest.json";m=json.loads(path.read_text())
    if (m["step"]!=30000 or m["diagnostic_only"] or m["scene"]!=row["scene"] or m["host"]!=row["host"] or str(m["seed"])!=row["seed"] or
            m["revision"]!=revision or m["checkpoint_sha"]!=file_hash(folder/"gaussians.pt") or m["fixed_config_sha"]!=file_hash(folder/"config.toml")
            or m["config_sha"]!=file_hash(folder/"external.toml") or set(m["files"])!=set(map(str,range(50)))):
        raise ValueError("External fixed endpoint identity/config differs")
    for f,h in m["files"].items():
        if file_hash(folder/"ply"/f"point_cloud_{f}.ply")!=h:raise ValueError("External endpoint PLY mismatch")
    return dict(step=30000,cap=3,identity=m,checkpoint_sha256=m["checkpoint_sha"],manifest_sha256=file_hash(path))


def actual_status(root,row):
    root=Path(root)
    task=root/"status"/(row["task_id"]+".json");data=json.loads(task.read_text())
    if data["task_id"]!=row["task_id"] or data["host"]!=row["host"]:raise ValueError("Queue task identity differs")
    folder=root/"external"/SCENES[row["scene"]]/"FTGS" if row["kind"]=="external" else root/SCENES[row["scene"]]/(f"seed_{row['seed']}" + ("_C" if row["arm"] == "C" else ""))/"skins"/row["arm"]
    status=data["status"];endpoints={}
    if status=="completed":
        endpoints={"30000":external_endpoint(folder,row,data["revision"])} if row["kind"]=="external" else native_endpoints(folder,row,data["revision"],(15000,30000))
    elif status=="failed" and row["kind"]!="external":
        mid=folder/"stage2/checkpoints/step_015000.pt"
        if mid.is_file():
            endpoints=native_endpoints(folder,row,data["revision"],(15000,))
            status="stopped_15k"
    elif status not in ("failed","not_admitted"):raise ValueError("Unknown queue state")
    return dict(status=status,source=str(root),receipt=str(task),sha256=file_hash(task),evidence=data,endpoints=endpoints)


def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--L",type=Path,required=True);p.add_argument("--W",type=Path,required=True);p.add_argument("--B",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result={}
    for host in "LWB":
        for r in matrix(host):result[r["task_id"]]=actual_status(getattr(a,host),r)
    atomic_json(a.output,result)


if __name__=="__main__":main()
