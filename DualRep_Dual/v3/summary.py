"""CPU report-only collection; never starts a trainer or relabels absent scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from DualRep_Dual.utils.io import file_hash,atomic_json
from DualRep_Dual.v3.dataset import frames,ACTOR_DEV,N3_NAMES
from DualRep_Dual.v3.decision import measures
from DualRep_Dual.v3.queue import matrix
from DualRep_Dual.v3.scoring import write_rows


def bind_score_to_endpoint(meta,actual,row):
    from DualRep_Dual.v3.identity import stable_run
    expected=actual['endpoints'].get(str(meta['step']))
    if expected is None or meta['checkpoint_sha']!=expected['checkpoint_sha256'] or meta['endpoint_receipt']!=expected or meta['degree']>expected['cap']:
        raise ValueError('Score does not belong to actual archived endpoint/step/readout')
    declared=meta['subject'] if row['kind']=='external' else stable_run(meta['subject'])
    if declared!=expected['identity']:raise ValueError('Score producer receipt/config/parent/warmup mismatched')


def required_readouts(row,status):
    if status not in ("completed","stopped_15k"):return set()
    if row["kind"]=="external" and status!="completed":raise ValueError("External has no 15k endpoint")
    step=30000 if status=="completed" else 15000
    deg=[3,1,0] if row["arm"] in ("A","S","PS","P") else [0] if row["arm"]=="H0" else [3] if row["kind"]=="external" or row["arm"]=="C" else [1]
    return {(step,d) for d in deg}


def main():
    p=argparse.ArgumentParser();p.add_argument("inventory",type=Path,help="JSON keyed by exact matrix task ID: status, scores=[folders], evidence")
    p.add_argument("output",type=Path);a=p.parse_args()
    tasks=[r for host in "LWB" for r in matrix(host)]
    inventory=json.loads(a.inventory.read_text("utf8"));known={r["task_id"] for r in tasks}
    if set(inventory)!=known:raise ValueError(f"Explicit status required for all {len(tasks)} matrix rows")
    if a.output.exists():raise FileExistsError(a.output)
    states=[];strata=[]
    for row in tasks:
        id_=row["task_id"];item=inventory[id_];status=item["status"]
        if status not in ("completed","stopped_15k","failed","not_admitted"):raise ValueError(status)
        from DualRep_Dual.v3.inventory import actual_status
        actual=actual_status(Path(item['source']),row)
        if any(actual[k]!=item[k] for k in ('status','receipt','sha256','evidence','endpoints')):raise ValueError('Inventory differs from actual queue/artifacts')
        states.append(dict(task_id=id_,status=status,evidence=json.dumps(item['evidence'],sort_keys=True)))
        recorded=set()
        for folder in map(Path,item.get("scores",[])):
            meta,data=measures(folder);sub=meta['subject']
            bind_score_to_endpoint(meta,actual,row)
            if sub["scene"]!=row["scene"] or sub.get("host",row["host"])!=row["host"] or sub.get("arm","FTGS")!=row["arm"] or int(sub["seed"])!=int(row["seed"]):
                raise ValueError("Task/score origin mismatch")
            cams={c for f,c in data};fs=frames(row["scene"])
            wanted={n+'.png' for n in (ACTOR_DEV if row['scene']=='Bass42' else {f'cam{i:02d}' for i in range(21)}-set(N3_NAMES))}
            if cams!=wanted or set(data)!={(f,c) for f in fs for c in cams}:raise ValueError("Incomplete scored endpoint")
            key=(meta['step'],meta['degree'],meta.get('baseline_sha'),meta.get('baseline_degree'))
            if key in recorded:raise ValueError("Duplicate endpoint")
            recorded.add(key)
            groups={"all":list(data.values()),**{c:[r for (f,n),r in data.items() if c==n] for c in cams}}
            if row["scene"]=="Bass42":
                for seg in ("early","middle","late"):groups[seg]=[r for r in data.values() if r["stage"]==seg]
            for group,records in groups.items():
                means={}
                for k in records[0]:
                    if k not in ("frame","camera","stage"):
                        arr=[float(r[k]) for r in records if r.get(k) not in ("",None)]
                        if not np.isfinite(arr).all():raise ValueError("Invalid metrics")
                        if arr:means[k]=float(np.mean(arr))
                strata.append(dict(task_id=id_,step=key[0],degree=key[1],stratum=group,baseline_sha=key[2],baseline_degree=key[3],keys=len(records),**means))
        if status in ("completed","stopped_15k"):
            if not required_readouts(row,status)<={(k[0],k[1]) for k in recorded}:raise ValueError("Completed model lacks required centralized score readouts: "+id_)
    a.output.mkdir(parents=True)
    write_rows(a.output/"matrix_status.csv",states)
    if strata:write_rows(a.output/"strata.csv",strata)
    from collections import Counter
    count=Counter(r["status"] for r in states)
    text="# V3 screening inventory\n\n"+", ".join(k+": "+str(v) for k,v in sorted(count.items()))+".\n\n"
    text+="See matrix_status.csv and strata.csv (if scored). Cross-host rows are not causal contrasts. Use decision.py with explicitly matched baselines for preregistered screens. No scientific promotion is inferred from completion.\n"
    (a.output/"results_v3.md").write_text(text,encoding="utf8")


if __name__=="__main__":main()
