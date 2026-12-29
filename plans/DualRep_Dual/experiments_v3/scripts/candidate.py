"""Read-only intake manifest: modified/tracked files, untracked code, and ignored tests."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[4]


def git(*args):
    return subprocess.check_output(["git","-c","safe.directory="+ROOT.as_posix(),"-C",str(ROOT),*args])


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    names=set()
    for cmd in (("diff","HEAD","--name-only","-z"),("ls-files","--others","--exclude-standard","-z")):
        names.update(n.decode("utf8") for n in git(*cmd).split(b"\0") if n)
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/"DualRep_Dual/tests").glob("*.py"))
    main=Path(git("rev-parse","--path-format=absolute","--git-common-dir").decode().strip()).parent
    records={n:sha(ROOT/n) if (ROOT/n).is_file() else None for n in sorted(names)}
    originals={n:sha(main/n) for n in records if n.startswith("DualRep_Dual/tests/") and (main/n).is_file()}
    if any(records[n]!=v for n,v in originals.items()):raise ValueError("Historical test bytes changed")
    obj=dict(base=git("rev-parse","HEAD").decode().strip(),files=records,original_test_sources=originals)
    digest=hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    print(json.dumps(dict(**obj,candidate_sha256=digest),indent=2))


if __name__=="__main__":main()
