"""Assemble measured admission receipts from actual bound artifacts, never pass flags."""
import argparse
import json
from pathlib import Path

from DualRep_Dual.utils.io import atomic_json,file_hash
from DualRep_Dual.v3.preflight import evidence,HARDWARE_SCHEMA
from DualRep_Dual.v3.replay import bind,verify_roundtrip,verify_recovery,artifact
from DualRep_Dual.v3.queue import matrix


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="mode",required=True)
    r=s.add_parser("roundtrip");r.add_argument("profile",type=Path);r.add_argument("source",type=Path);r.add_argument("destination",type=Path);r.add_argument("bundle",type=Path);r.add_argument("output",type=Path);r.add_argument('--destination-bundle',type=Path,required=True);r.add_argument('--recovery',type=Path,required=True);r.add_argument('--source-image',type=Path);r.add_argument('--destination-image',type=Path)
    f=s.add_parser("receipt");f.add_argument("prepare",type=Path);f.add_argument("joints",type=Path);f.add_argument("warmup",type=Path);f.add_argument("profile",type=Path);f.add_argument("recovery",type=Path);f.add_argument("roundtrip",type=Path);f.add_argument("parent_manifest",type=Path);f.add_argument("warmup_manifest",type=Path);f.add_argument("output",type=Path)
    x=s.add_parser('external');x.add_argument('probe',type=Path);x.add_argument('repo',type=Path);x.add_argument('root',type=Path);x.add_argument('scene',choices=('Cook50','Flame50'));x.add_argument('gpu');x.add_argument('revision');x.add_argument('output',type=Path);x.add_argument('--allow-native-stop-on-failure',action='store_true')
    m=s.add_parser("matrix");m.add_argument("host",choices="LWB");m.add_argument("revision");m.add_argument("output",type=Path);m.add_argument("receipts",nargs="+",type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.mode=="roundtrip":
        profile=json.loads(a.profile.read_text())
        rec=json.loads(a.recovery.read_text());verify_recovery(rec)
        if any(rec[k]!=profile[k] for k in ("machine_name","host","revision","code_sha")):raise ValueError("Profile and recovery belong to different physical hosts/revisions")
        q={k:rec[k] for k in ("machine_name","gpu","host","scene","arm","revision","train_seal","placement_fingerprint","seed","recipe_sha","code_sha","parent_sha256","warmup_sha256")}
        q.update(mode="local_loopback" if rec["host"]=="B" else "cross_host",recovery=bind(a.recovery),source=bind(a.source),destination=bind(a.destination),bundle=bind(a.bundle),destination_bundle=bind(a.destination_bundle))
        if a.source_image:q['rebound_source_image']=bind(a.source_image)
        if a.destination_image:q['rebound_destination_image']=bind(a.destination_image)
        q["rgb_metrics"]=verify_roundtrip(q,return_metrics=True);atomic_json(a.output,q)
    elif a.mode=="receipt":
        profile=json.loads(a.profile.read_text());q={k:profile[k] for k in ("machine_name","gpu","host","scene","arm","revision","train_seal","placement_fingerprint","seed","recipe_sha","code_sha","parent_sha256","warmup_sha256")}
        logs=[json.loads(l) for l in Path(profile["raw_log"]).read_text().splitlines()]
        parent=json.loads(a.parent_manifest.read_text());warm=json.loads(a.warmup_manifest.read_text())
        q.update(schema=HARDWARE_SCHEMA,prepare=str(a.prepare.resolve()),joints=str(a.joints.resolve()),warmup=str(a.warmup.resolve()),
                 hot_steps=len(profile["seconds"]),sec_per_step=sum(profile["seconds"])/len(profile["seconds"]),
                 startup_hours=sum(x["wall_seconds"] for x in logs if x["step"]<=1000)/3600,
                 parent_hours=parent["total_elapsed_seconds"]/3600,warmup_hours=warm["total_elapsed_seconds"]/3600,
                 profile_ref=bind(a.profile),resume_ref=bind(a.recovery),roundtrip_ref=bind(a.roundtrip),
                 parent_manifest=bind(a.parent_manifest),warmup_manifest=bind(a.warmup_manifest))
        evidence(q);atomic_json(a.output,q)
    elif a.mode=='external':
        from DualRep_Dual.v3.external import verify_external
        q=dict(kind='external',scene=a.scene,arm='FTGS',seed=17,host='B',gpu=a.gpu,revision=a.revision,probe_run=str(a.probe.resolve()),probe_manifest_sha=file_hash(a.probe/'external_manifest.json'),repo=str(a.repo.resolve()),root=str(a.root.resolve()),allow_native_stop_on_failure=a.allow_native_stop_on_failure)
        verify_external(q,a.repo,a.scene,a.root,a.gpu,a.revision);atomic_json(a.output,q)
    else:
        rows=matrix(a.host);tasks={};cards={};host_pair=None
        for path in a.receipts:
            q=json.loads(path.read_text());ref=bind(path);bound=dict(receipt=ref['path'],sha256=ref['sha256'])
            if q['host']!=a.host or q['revision']!=a.revision:raise ValueError("Wrong host or revision")
            if q.get('kind')=='external':
                from DualRep_Dual.v3.external import verify_external
                verify_external(q,Path(q['repo']),q['scene'],Path(q['root']),q['gpu'],q['revision'])
                ids=[r['task_id'] for r in rows if r['scene']==q['scene'] and r['kind']=='external' and r['arm']==q['arm']]
                if len(ids)!=1 or ids[0] in tasks:raise ValueError("External identity")
                tasks[ids[0]]=bound
            else:
                key=(q['machine_name'],q['resume_ref']['sha256'],q['roundtrip_ref']['sha256'])
                if host_pair is not None and key!=host_pair:raise ValueError("Use one shared replay and 5080 roundtrip per host")
                if q['gpu'] in cards:raise ValueError("One measured representative per physical GPU")
                evidence(q,check_host=host_pair is None);host_pair=key;cards[q['gpu']]=bound
        atomic_json(a.output,dict(schema=HARDWARE_SCHEMA,host=a.host,revision=a.revision,gpus=cards,tasks=tasks))



if __name__=="__main__":main()
