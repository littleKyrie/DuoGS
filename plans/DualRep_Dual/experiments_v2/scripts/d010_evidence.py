"""Reverify each primary result against its terminal model, trajectory and intervention parents."""
from functools import lru_cache
from pathlib import Path
import d010_reproduce as q
a=q.a
require=q.require

@lru_cache(None)
def keyed(path):
    return a.sha(path)

def apply(key,path,expected):
    p=Path(path).resolve(strict=True); h=keyed(p)
    require(expected==h,"artifact mismatch: "+str(p))
    return {"role":key,"path":str(p),"bytes":p.stat().st_size,"sha256":h}

def add_records(role,root,records):
    require([r["frame"] for r in records]==list(range(74,116)),"expected all 42 frames")
    return [apply(role,a.child(root,r["file"]),r["sha256"]) for r in records]

def main():
    out={}
    hist=list(q.HIST)
    for name in hist+list(a.ARMS):
        if name in hist:
            src=a.V/"scores"/"reused_5080"/("score-"+name); parent=a.LOCAL/("motion-A-safe" if name.startswith("bind") else name)
            run=a.LOCAL/name; train=a.BASE;warm=a.LOCAL/"bind-A-safe-warm";field=a.LOCAL/"bind-A-safe-field"
        else:
            src=a.V/"scores"/name
            train,parent,run,warm,field=a.paths(name)
        meta,rows,_=a.rep.read_scores(src)
        require(len(rows)==168 and meta["frames"]==list(range(74,116)) and Path(meta["run_dir"]).resolve()==run.resolve(),"score provenance")
        rr=a.load(run/"run.json");sig=rr.pop("signature")
        require(sig==a.digest(rr)==meta["run_signature"],"run signature")
        inputs=a.load(train/"v2_inputs.json")
        require(a.digest(inputs)==rr["inputs"]==meta["inputs"],"training manifest")
        roots={"src":str(src),"run":str(run),"inputs":str(train),"joints":str(parent),"terminal_model":meta["model"]}
        A=parent/"stage1/joints"; mass=[apply("joint-index",A/"index.json",meta["model"]["archive"])]
        index=a.load(A/"index.json");mass+=add_records("joint-frame",A,index["frames"])
        if rr["stage"]=="joints":
            for r in index["frames"]:
                f=r["frame"];h=meta["model"]["ply"][str(f)]
                require(h==r["source_sha256"],"ply to track mismatch")
                mass.append(apply("motion-ply",run/f"stage1/track/ckt/point_cloud_{f}.ply",h))
        else:
            roots.update(warmup=str(warm),field=str(field))
            C=run/"stage2/checkpoints/step_030000.pt";mass.append(apply("terminal",C,meta["model"]["checkpoint"]))
            e=rr["experiment"];w=a.load(warm/"warmup.json");fi=a.load(field/"index.json")
            require(w["signature"]==e["warm_signature"] and w["sha256"]==e["warm_sha"]==fi["warm_sha"],"warmup seal")
            require(fi["archive_hash"]==rr["archive"]==meta["model"]["archive"] and fi["inputs_hash"]==rr["inputs"],"field provenance")
            mass.append(apply("warmup",warm/f"stage2/checkpoints/step_{w['step']:06d}.pt",w["sha256"]))
            mass.append(apply("field-index",field/"index.json",e["field_index"]))
            mass+=add_records("field-frame",field,fi["records"])
        out[name]=dict(roots=roots,artifacts=mass,rows=len(rows),manifest_sha256=a.sha(src/"score_manifest.json"),
             run_signature=sig,prepared_manifest_digest=rr["inputs"],status="verified")
    require(len(out)==13,"wrong number of results")
    q.evidence("model_artifacts_13",out)
    print("VERIFIED",len(out),"arms,",sum(len(d["artifacts"]) for d in out.values()),"model/parent files including shared references")
if __name__=="__main__":main()

