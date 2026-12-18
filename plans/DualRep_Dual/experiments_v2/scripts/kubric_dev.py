"""Freeze-aware manual runner for two MV-Kubric development scenes; no sweep or tuning.

Print auditable argv with --plan first. Each launch is opt-in; never automatically
starts the next stage. Outputs are immutable. No test split or held-out view endpoint.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

SCRIPTS=Path(__file__).resolve().parent
REPO=SCRIPTS.parents[3]
sys.path.insert(0,str(REPO))
CONFIG=SCRIPTS.parent/"configs/kubric_asafe_dev.yaml"
SCENES=("90068","90094")
FRAMES=list(map(str,range(24)))


def binding(inpath,trial,scene,report_path):
    """Check the prepared tree against the operator's exact intended source, not just its name."""
    from DualRep_Dual.v2.inputs import directory_identity,load,sha,verify
    m=verify(inpath);s=m["spec"];report=load(report_path)
    if (Path(m["source"]).resolve(strict=True)!=trial.resolve(strict=True) or
            m["source_identity"]!=directory_identity(trial) or s["scene"]!=scene or
            s["calibration"]["sha256"]!=sha(trial/"metadata.yaml") or
            report["schema"]!="kubric-train-geometry/1" or report["scene"]!=scene or
            report["split_sha256"]!=sha(inpath/"v2_inputs.json") or
            s["schema"]!=2 or s.get("time_basis")!="original_frame_index" or s["fps"]!=1. or
            s["root_seed"]!=0 or s["background"]!="real" or s["unit"]!="kubric_scene_unit" or
            s["reference_size"]!=[512,512] or s["calibration"]["format"]!="mvkubric" or
            s["initialization"]!={"kind":"random","count":100000,"extent":1.15} or
            s["train"]!=["view_0","view_1","view_2"] or s["development"]!=["view_3"] or
            s["heldout"]!=[f"view_{i}" for i in range(4,10)] or s["frames"]!=list(range(24)) or
            any((r["w"],r["h"])!=(512,512) for r in load(inpath/"transforms.json")["frames"])):
        raise ValueError("Prepared inputs differ from this trial, geometry audit or locked development recipe")
    return m


def argv(a):
    if a.stage in ("h4a","depth","summary"):
        raise ValueError("C004 has no approved projection/association protocol: H4a, development depth, and pooled scores are blocked. Run kubric_gt_preflight.py for diagnosis. No file or flag unlocks them.")
    d=a.out_root.resolve(); data=a.data.resolve()
    for protected in (data,REPO):
        if d==protected or d in protected.parents or protected in d.parents:
            raise ValueError("Choose a separate output root outside the repository and dataset")
    if not data.is_dir(): raise ValueError("Dataset root is missing")
    scenes=([a.scene] if a.scene else list(SCENES))
    if a.stage=="train" and not a.scene: raise ValueError("Train one explicit scene per command")
    if a.stage=="train" and not (a.accept_training_recipe or a.plan):
        raise ValueError("Review the training geometry, fixed root seed, original-frame time and inherited budget; use --accept-training-recipe to train")
    cli=[sys.executable,"-B",str(SCRIPTS/"v2.py")]
    cmds=[]
    for scene in scenes:
        bundle=d/(scene+"-prepared");inp=bundle/"train";trial=data/"val"/scene/"trial"
        run=d/(scene+"-joints");archive=run/"stage1/joints";field=d/(scene+"-field")
        if a.stage!="prepare" and not a.plan:
            m=binding(inp,trial,scene,d/(scene+"-geometry.json"))
            if a.stage=="visualize":
                from DualRep_Dual.v2.inputs import load,digest,sha
                idx=load(field/"index.json")
                if idx["scene"]!=scene or idx["input_hash"]!=digest(m) or idx["trajectory_hash"]!=sha(archive/"index.json"):
                    raise ValueError("Visualization inputs and archive are not this scene's frozen observations")
        if a.stage=="prepare":
            cmds.extend([cli+["kubric-prepare","--trial",str(trial),"--out",str(bundle),"--views","view_0","view_1","view_2",
                "--frames",*FRAMES,"--frame-time","--seed","0","--random-points","100000","--random-extent","1.15"],
                cli+["preview","--spec",str(bundle/"split.json")],cli+["audit","--inputs",str(inp)],
                [sys.executable,"-B",str(SCRIPTS/"kubric_train_audit.py"),"--inputs",str(inp),"--out",str(d/(scene+"-geometry.json"))]])
        elif a.stage=="train":
            cmds.append(cli+["train","--stage","joints","--mode","A-safe","--inputs",str(inp),"--config",str(CONFIG),"--out",str(run)])
        elif a.stage=="extract":
            cmds.extend([cli+["archive","--archive",str(archive)],cli+["extract","--inputs",str(inp),"--archive",str(archive),
                "--out",str(field),"--resolution","1","--frames",*FRAMES]])
        elif a.stage=="visualize":
            cmds.append(cli+["visualize","--observations",str(field),"--frame",str(a.frame),"--out",str(d/(scene+f"-f{a.frame}.ply"))])
    return cmds


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("stage",choices=("prepare","train","extract","h4a","depth","summary","visualize"))
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out-root",type=Path,required=True)
    p.add_argument("--scene",choices=SCENES);p.add_argument("--frame",type=int,choices=range(24),default=0)
    p.add_argument("--accept-training-recipe",action="store_true")
    p.add_argument("--plan",action="store_true",help="print commands and do not execute")
    a=p.parse_args();commands=argv(a)
    for cmd in commands:
        print(json.dumps(cmd,ensure_ascii=False),flush=True)
        if not a.plan: subprocess.run(cmd,cwd=REPO,check=True)


if __name__=="__main__":main()
