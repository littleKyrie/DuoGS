"""Score-only runner: one GPU, three already trained Linux endpoints, no queue/train imports."""
import argparse, datetime, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCENE = ROOT / "output/DualRep_Dual/v2/actor4_bass_074_115"
ARMS = ("A-safe-D", "A-safe-X", "A-safe-D-same")
ADAPTER = Path(__file__).with_name("actor4_import_score.py")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after-d-a", action="store_true", help="wait at most ten minutes for this existing score")
    args=p.parse_args()
    import actor4_import_score as a
    local=a.load(a.SCORES/"score-bind-A-safe-A/score_manifest.json")
    for i in range(120 if args.after_d_a else 1):
        if (SCENE/"scores/D-A/import.json").is_file(): break
        if not args.after_d_a: raise RuntimeError("D-A not finished")
        time.sleep(5)
    else: raise TimeoutError("D-A still incomplete; will not overlap another scoring job")
    def verified(arm):
        path=SCENE/"scores"/arm
        m,rows,_=a.rep.read_scores(path)
        rec=a.load(path/"import.json")
        a.require(len(rows)==168 and m["sources"]==local["sources"] and m["scorer"]==local["scorer"],"partial grid or scorer/GT mismatch")
        a.require(m["environment"]==local["environment"] and rec["manifest_sha256"]==a.sha(path/"score_manifest.json"),"environment/receipt mismatch")
        a.require(rec["argv"][-1]==arm and m["model"]["checkpoint"]==a.sha(a.paths(arm)[2]/"stage2/checkpoints/step_030000.pt"),"terminal provenance mismatch")
        if arm in ARMS:
            a.require(len(rec["audit"]["pixel_equivalence"])==168,"missing full Linux pixel equivalence")
        return rec["manifest_sha256"]
    print("verified D-A",verified("D-A"),flush=True)
    for arm in ARMS:
        path=SCENE/"scores"/arm
        if not path.exists():
            tag=datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            log=SCENE/"logs"/f"{arm}.{tag}.log"
            print("score",arm,log,flush=True)
            with log.open("x",encoding="utf-8") as out:
                subprocess.run([sys.executable,"-B","-u",str(ADAPTER),arm],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
        print("verified",arm,verified(arm),flush=True)

if __name__=="__main__":main()

