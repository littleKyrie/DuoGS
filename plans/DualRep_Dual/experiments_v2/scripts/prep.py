"""Preparation presets. The trainer reads only the resulting physically isolated tree."""
from pathlib import Path
import numpy as np

from DualRep_Dual.v2.inputs import digest,dump,load,output_path,prepare,sha


def actor4(source,consumer,out,frames,split,seed):
    from DualRep_Dual.v2.actor4_contract import source_protected_paths

    source,consumer=Path(source).resolve(),Path(consumer).resolve()
    protected=source_protected_paths(source,split=split)
    out=output_path(out,source,consumer,*protected)
    cameras={"ring4":[0,24,30,60],"ring8":[0,3,24,30,37,50,56,60]}
    names=[f"{i}.png" for i in cameras[split]]
    rom=load(source/"roma_init_manifest.json"); past=load(consumer)
    calibration=source/"sparse"/"0"
    pcl=calibration/"points3d.ply"
    if (rom["source_split"]!=split or set(rom["camera_list"])!=set(cameras[split])
        or rom["source_frame"]!=74 or not rom["heldout_isolated"] or Path(past["data"]["source_path"]).resolve()!=source
        or past["initialization"]["sha256"]!=sha(pcl) or frames[0]!=74 or max(frames)>115):
        raise ValueError("Actor4 RoMa provenance/consumer mismatch")
    out.mkdir(parents=True,exist_ok=False)
    ev=dict(sha256=sha(pcl),cameras=names,source_frame=74,source_generator_manifest=sha(source/"roma_init_manifest.json"),
            consumer_manifest=sha(consumer))
    dump(out/"init_evidence.json",ev)
    spec=dict(schema=1,scene="Actor4_Bass",train=names,development=[f"{i}.png" for i in (3,37,50,56)] if split=="ring4" else [],
              heldout=[f"{i}.png" for i in (2,4,8,11,15,17,21,28,38,74)],frames=frames,fps=30.,unit="Actor4_world",
              background="white",root_seed=seed,reference_size=[2048,1080],calibration=dict(format="colmap",
              origin="fixed V1 calibration; upstream reconstruction provenance not independently established",cameras=names,
              sha256=digest({n:sha(calibration/n) for n in ("images.txt","cameras.txt")})),initialization=dict(kind="train_ply",
              ply=str(pcl),sha256=sha(pcl),cameras=names,source_frame=74,evidence=str(out/"init_evidence.json"),
              evidence_sha256=sha(out/"init_evidence.json")))
    dump(out/"split.json",spec)
    return prepare(out/"split.json",source,out/"train")


def kubric(source,out,views,frames,fps,seed,random_points,*,frame_time=False,random_extent=1.15):
    source=Path(source).resolve()
    out=output_path(out,source)
    if source.name!="trial" or source.parent.parent.name!="val":
        raise ValueError("This stage enables val development only; test scenes require a separate freeze")
    if frame_time and fps!=1.0:
        raise ValueError("Frame-index time cannot use a physical FPS")
    if not set(views)<={f"view_{n}" for n in range(4)} or not views:
        raise ValueError("Invalid MV-Kubric development split")
    out.mkdir(parents=True,exist_ok=False)
    spec=dict(schema=1,scene=source.parent.name,train=views,development=sorted({f"view_{n}" for n in range(4)}-set(views)),
              heldout=[f"view_{n}" for n in range(4,10)],frames=frames,fps=fps,unit="kubric_scene_unit",
              background="real",root_seed=seed,reference_size=[512,512],
              calibration=dict(format="mvkubric",origin="publisher fixed simulated cameras; selected train rows only",
                               cameras=views,sha256=sha(source/"metadata.yaml")),
              initialization=dict(kind="random",count=random_points,extent=random_extent))
    if frame_time:
        spec.update(schema=2,time_basis="original_frame_index")
    dump(out/"split.json",spec)
    return prepare(out/"split.json",source,out/"train")
