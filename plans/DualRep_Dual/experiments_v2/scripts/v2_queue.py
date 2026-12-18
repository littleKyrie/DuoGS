"""Optional serial executor for trusted locally generated DualRep plans. No training defaults.

SHA-256 seals bind content, not identity: inspect plans before running. A plan is a list of
exact native commands. Dry-run only prints; it never claims to validate output artifacts.
For a failed/dirty/interrupted attempt, choose new paths and a NEW queue ID. There is no
implicit training-checkpoint restore. State and resource locks are local to one computer.
"""
import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import re
import signal
import struct
import subprocess
import sys
import uuid
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))

TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")


class Problem(ValueError):
    pass


class ArtifactProblem(Problem):
    pass


class SystemStop(Problem):
    pass


def require(test, msg):
    if not test:
        raise Problem(msg)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def seal(obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def atomic(path, obj):
    tmp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def token(s):
    return isinstance(s, str) and TOKEN.fullmatch(s) and not s.endswith(".") and not Path(s).is_reserved()


def checked(raw):
    require(isinstance(raw, str) and raw and "\0" not in raw, "invalid path")
    p = Path(raw)
    require(p.is_absolute() and ".." not in p.parts and not p.is_reserved(), f"need safe absolute path: {raw}")
    if os.name == "nt":
        require(all(":" not in x and x.rstrip(" .") == x and not Path(x).is_reserved()
                    for x in p.parts[1:]), f"ambiguous Windows path: {raw}")
    for q in (p, *p.parents):
        require(not q.is_symlink() and not getattr(q, "is_junction", lambda: False)(), f"linked path: {q}")
    return p


def inside(a, b):
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def fingerprint(raw):
    p = checked(str(raw))
    if p.is_file():
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    require(p.is_dir(), f"missing required artifact: {p}")
    rows = []
    def raise_error(exc):
        raise exc
    for top, dirs, files in os.walk(p, onerror=raise_error, followlinks=False):
        for name in sorted(dirs + files):
            q = checked(str(Path(top) / name))
            rel = q.relative_to(p).as_posix()
            if q.is_dir():
                rows.append([rel, "d"])
            else:
                require(q.is_file(), f"irregular artifact: {q}")
                rows.append([rel, "f", fingerprint(q)])
    return seal({"tree": sorted(rows)})


def validate(plan, location, state):
    require(isinstance(plan, dict) and set(plan) in ({"version", "profile", "tasks", "sha256"},{"version", "profile", "tasks", "sha256","protected_roots"}),
            "expected version/profile/tasks/sha256")
    require(plan["sha256"] == seal({k: v for k, v in plan.items() if k != "sha256"}), "plan seal mismatch")
    require(type(plan["version"]) is int and plan["version"] == 1, "unknown plan version")
    require(plan["profile"] in ("smoke", "development", "full"), "unknown plan profile")
    require(type(plan["tasks"]) is list and plan["tasks"], "empty task registry")
    by_id, owned, external = {}, {}, set()
    base = {"id", "stage", "group", "argv", "cwd", "deps", "inputs", "outputs", "resource", "optional"}
    for t in plan["tasks"]:
        require(type(t) is dict and base <= t.keys() <= base | {"cost", "unavailable", "artifacts", "report_for","delivery"}, "invalid task schema")
        tid = t["id"]
        require(all(token(t[k]) for k in ("id", "stage", "group")), "invalid task id/stage/group")
        require(tid.lower() not in {x.lower() for x in by_id}, f"duplicate task: {tid}")
        require(t["resource"] in ("cpu", "gpu") and type(t["optional"]) is bool, f"bad task flags: {tid}")
        for k in ("cost", "unavailable"):
            require(k not in t or isinstance(t[k], str) and t[k].strip(), f"bad {k}: {tid}")
        require(all(type(t[k]) is list for k in ("argv", "deps", "inputs", "outputs")), f"bad list: {tid}")
        require(all(isinstance(d, str) and d in by_id for d in t["deps"])
                and len(set(t["deps"])) == len(t["deps"]), f"missing, forward or duplicate dependency: {tid}")
        cwd = checked(t["cwd"])
        require(cwd.is_dir(), f"missing cwd: {cwd}")
        argv = t["argv"]
        require(all(isinstance(a, str) and "\0" not in a for a in argv), f"bad argv: {tid}")
        require("unavailable" in t or (argv and t["outputs"]), f"empty command or outputs: {tid}")
        if "report_for" in t:
            ids = t["report_for"]
            require(t["stage"] == "summary" and t["resource"] == "cpu" and not t["deps"],
                    "report-only tasks must be CPU summary tasks without hard dependencies")
            require("unavailable" not in t and type(ids) is list and ids, "empty report-only registry")
            require(all(isinstance(i, str) and i in by_id and "report_for" not in by_id[i]
                        for i in ids) and len(set(ids)) == len(ids), "invalid report-only registry")
            for i in ids:
                require("unavailable" in by_id[i] or len(by_id[i]["outputs"]) == 1,
                        f"report input must have one output directory: {i}")
            require(not any(a.startswith("--") and any(flag.startswith(a.split("=", 1)[0])
                        for flag in ("--scores", "--not-run")) for a in argv[1:]),
                    "scheduler owns --scores/--not-run for report-only tasks")
        if argv:
            exe = checked(argv[0])
            require(exe.is_file(), f"missing executable: {exe}")
            external.add(exe)
        for inp in t["inputs"]:
            require(isinstance(inp, dict) and set(inp) in ({"path", "sha256"}, {"path", "from"}), "bad input")
            path = checked(inp["path"])
            if "from" in inp:
                require(inp["from"] in t["deps"] and owned.get(path) == inp["from"], f"undeclared parent: {path}")
            else:
                require(isinstance(inp["sha256"], str) and HEX.fullmatch(inp["sha256"]), f"missing hash: {path}")
                external.add(path)
        require(len({checked(v["path"]) for v in t["inputs"]}) == len(t["inputs"]), f"duplicate inputs: {tid}")
        for raw in t["outputs"]:
            path = checked(raw)
            require(not any(inside(path, old) for old in owned), f"overlapping task outputs: {path}")
            require(path != path.parent and not cwd.is_relative_to(path), "output contains working directory")
            owned[path] = tid
        arts = t.get("artifacts", [])
        require(type(arts) is list, "invalid required artifact list")
        for art in arts:
            path = checked(art)
            require(any(path.is_relative_to(checked(r)) for r in t["outputs"]), f"artifact outside output: {path}")
        by_id[tid] = t
    for p in external | {location}:
        require(not any(inside(p, q) for q in owned), f"input/output overlap: {p}")
    if state is not None:
        # Keep old Actor4 plans safe too: derive roots from their canonical prepare command.
        protected=[checked(p) for p in plan.get("protected_roots",[])]
        for t in by_id.values():
            av=t["argv"]
            if "actor4-prepare" in av and "--source" in av and "--out" in av:
                from DualRep_Dual.v2.actor4_contract import source_protected_paths
                protected.extend(source_protected_paths(checked(av[av.index("--source")+1])))
                protected.append(checked(av[av.index("--out")+1]))
        require(not any(inside(state,p) for p in protected), "state overlaps protected data, history or prepared inputs")
        require(not any(inside(state, p) for p in {*owned, *external, location}), "state overlaps I/O or plan")
    return by_id


def choose(tasks, args):
    rows = list(tasks.values())
    ids = [t["id"] for t in rows]
    def matches(t, name):
        return name in (t["id"], t["stage"])
    def bound(name, last):
        if name is None:
            return len(rows)-1 if last else 0
        hits = [i for i, t in enumerate(rows) if matches(t, name)]
        require(hits, f"unknown range endpoint: {name}")
        return hits[-1] if last else hits[0]
    lo, hi = bound(args.start, False), bound(args.until, True)
    require(lo <= hi, "reversed range")
    only = set(args.only.split(",")) if args.only else set()
    groups = set(args.group.split(",")) if args.group else set()
    for key in only:
        require(any(matches(t, key) for t in rows), f"unknown selector: {key}")
    require(groups <= {t["group"] for t in rows}, "unknown group")
    result = {t["id"] for i, t in enumerate(rows) if lo <= i <= hi
              and (not only or any(matches(t, key) for key in only))
              and (not args.stage or args.stage == t["stage"]) and (not groups or t["group"] in groups)
              and (not t["optional"] or args.include_optional or t["id"] in only)}
    require(result, "empty selection (optional groups require --include-optional or explicit task id)")
    if args.with_deps:
        for tid in reversed(ids):
            if tid in result:
                result.update(tasks[tid]["deps"])
    return result


def pscommand(argv):
    return "& " + " ".join("'" + a.replace("'", "''") + "'" for a in argv)


def preview(tasks, chosen):
    for tid, t in tasks.items():
        print(json.dumps({"id": tid, "stage": t["stage"], "group": t["group"],
              "selected": tid in chosen, "unavailable": t.get("unavailable"),
              "cost": t.get("cost", "unspecified"), "resource": t["resource"], "deps": t["deps"],
              "report_for": t.get("report_for", []),
              "outputs": t["outputs"], "cwd": t["cwd"], "argv": t["argv"],
              "powershell": pscommand(t["argv"]) if t["argv"] and "report_for" not in t else None}, ensure_ascii=True))


@contextlib.contextmanager
def exclusive(path):
    # Intentionally fail closed on stale owner tokens. Never delete somebody else's lock.
    nonce = uuid.uuid4().hex
    try:
        f = path.open("x", encoding="utf8")
    except FileExistsError as e:
        raise SystemStop(f"busy or unclean lock: {path}; inspect owner/children before manual recovery") from e
    with f:
        json.dump({"pid": os.getpid(), "host": platform.node(), "nonce": nonce, "started": now()}, f)
        f.flush()
        os.fsync(f.fileno())
    try:
        yield
    finally:
        if read(path).get("nonce") == nonce:
            path.unlink()


def env_info():
    keys = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "PYTHONHASHSEED", "PYTHONPATH", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_PATH")
    return {"host": platform.node(), "platform": platform.platform(), "runner_python": sys.version,
            "runner_exe": sys.executable, "env": {k: os.environ.get(k) for k in keys}}


def signatures(t, verified):
    hashes = {}
    for rec in t["inputs"]:
        p = rec["path"]
        wanted = rec["sha256"] if "sha256" in rec else verified[rec["from"]]["outputs"][str(checked(p))]
        hashes[p] = fingerprint(p)
        require(hashes[p] == wanted, f"changed required input: {p}")
    # Active entry-point script and interpreter are always captured, even for a mock task.
    program = {t["argv"][0]: fingerprint(t["argv"][0])}
    for a in t["argv"][1:]:
        p = Path(t["cwd"]) / a
        if p.suffix.lower() in (".py", ".ps1") and p.is_file():
            program[str(p)] = fingerprint(p)
    return {"task": seal(t), "inputs": hashes, "program": program,
            "parents": {p: verified[p]["signature"] for p in t["deps"]}, "env": env_info()}


def failed_ancestors(tid,tasks,rows):
    pending=[tid]
    visited=set()
    failures={}
    while pending:
        i=pending.pop()
        if i in visited: continue
        visited.add(i)
        row=rows[i]
        if row["status"] in ("failed","blocked","interrupted"):
            failures[i]=dict(status=row["status"],reason=row.get("reason"),returncode=row.get("returncode"))
            if row.get("failure_kind"):
                failures[i]["failure_kind"]=row["failure_kind"]
        pending.extend(tasks[i]["deps"])
    return failures


def report_context(t, tasks, rows, verified):
    """Only read scientific directories with same-queue, content-checked receipts."""
    argv, basis = list(t["argv"]), []
    for tid in t["report_for"]:
        rec, row = verified.get(tid), rows[tid]
        source = tasks[tid]
        entry = {"task": tid, "optional": source["optional"]}
        if rec is not None:
            p = checked(source["outputs"][0])
            require(p.is_dir() and outputs(source,first=False) == rec["outputs"],
                    f"verified score changed during report preparation: {tid}")
            argv.extend(("--scores", str(p)))
            entry.update(status="completed", path=str(p), receipt=rec["signature"], outputs=rec["outputs"])
        else:
            reason = source.get("unavailable") or row.get("reason") or "no verified receipt"
            causes=failed_ancestors(tid,tasks,rows)
            entry.update(status=row["status"], reason=reason,failed_ancestors=causes)
            if causes:
                reason += "; upstream: "+json.dumps(causes,sort_keys=True)
            category=""
            if "delivery" in t:
                category=("optional-unselected: " if source["optional"] and not causes else
                          "required-upstream-failed: " if causes and not source["optional"] else "")
            argv.extend(("--not-run", f"{tid}={category}{row['status']}: {reason}"))
        basis.append(entry)
    return {"argv": argv, "basis": basis}


def outputs(t, *, first=True):
    if first and "delivery" not in t and any(a.endswith(("v2.py","actor4_eval.py","m1_diagnostics.py")) for a in t["argv"][1:]):
        require(not any(a in t["argv"] for a in ("motion-train","binding-warmup","binding-field","binding-train","score")),
                "regenerate Actor4 plan with scientific-delivery contracts")
    if first and "delivery" in t:
        from actor4_artifacts import verify_delivery
        try:
            verify_delivery(t)
        except (OSError,KeyError,IndexError,TypeError,ValueError,RuntimeError,EOFError,pickle.UnpicklingError,struct.error,zipfile.BadZipFile) as exc:
            raise ArtifactProblem(f"invalid {t['id']} science artifacts: {str(exc) or type(exc).__name__}") from exc
    for required in t.get("artifacts", []):
        p = checked(required)
        require(p.is_file() and p.stat().st_size > 0, f"missing/empty required result: {p}")
    digests = {}
    for path in t["outputs"]:
        p = checked(path)
        if p.is_dir():
            require(any(f.is_file() and f.stat().st_size > 0 for f in p.rglob("*")), f"empty required result: {p}")
        elif p.is_file():
            require(p.stat().st_size > 0, f"empty required result: {p}")
        digests[str(p)] = fingerprint(p)
    return digests


@contextlib.contextmanager
def resource_guard(key):
    """Machine-level Windows lease shared across worktrees/queue IDs, even if TEMP is denied.

    Exclusivity uses the *existence* of a named kernel object, not thread ownership. Pass
    its handle to the launched child, so killing only the queue cannot release its lease.
    The persistent per-queue journal independently fails closed after an unclean exit.
    """
    key = seal(key)
    if os.name != "nt":
        # Durable POSIX token remains on abrupt parent loss; inspect children before removal.
        with exclusive(Path("/tmp") / ("dualrep-v2-" + key + ".lock")):
            yield None
        return

    import ctypes
    from ctypes import wintypes
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    create = dll.CreateMutexW
    create.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    close = dll.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    h = create(None, False, "Global\\DualRepV2_" + key)
    err = ctypes.get_last_error()
    if not h:
        raise SystemStop(f"cannot obtain Windows resource lock: {ctypes.WinError(err)}")
    try:
        if err == 183:  # ERROR_ALREADY_EXISTS; even another queue ID/working directory conflicts.
            raise SystemStop("busy Windows resource lock; inspect the existing queue/child")
        os.set_handle_inheritable(h, True)
        yield h
    finally:
        close(h)


def deployment_failure(logdir, code):
    if code in (126, 127, 9009):
        return True
    for name in ("stderr.log", "stdout.log"):
        with (logdir / name).open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 65536))
            tail = f.read().lower()
        if any(token in tail for token in (b"[errno 28]", b"[winerror 112]", b"no space left on device",
               b"disk full", b"can\x27t open file", b"modulenotfounderror", b"dll load failed")):
            return True
    return False


def execute(t, rundir, row, persist):
    with contextlib.ExitStack() as guards, (rundir / "stdout.log").open("xb") as so, \
         (rundir / "stderr.log").open("xb") as se:
        leases = []
        if t["resource"] == "gpu":
            leases.append(guards.enter_context(resource_guard("gpu")))
        # Distinct queue IDs may point to the same new artifact before either creates it.
        for output in sorted(t["outputs"]):
            dest = checked(output)
            key = "output:" + os.path.normcase(str(dest))
            leases.append(guards.enter_context(resource_guard(key)))
            require(not dest.exists(), f"refuse existing output after lock: {dest}")
        launch = {}
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.lpAttributeList = {"handle_list": leases}
            launch.update(startupinfo=si, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            launch.update(start_new_session=True)
        child = subprocess.Popen(t["argv"], cwd=t["cwd"], stdout=so, stderr=se, shell=False, **launch)
        try:
            row["child_pid"] = child.pid
            persist()
            return child.wait()
        except BaseException:
            # The entry may start its own trainer process. Stop the whole process tree.
            if child.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                   capture_output=True, check=False)
                else:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
            raise


def run(plan, tasks, chosen, args, state):
    require(token(args.queue_id), "explicit safe queue ID required")
    state.mkdir(parents=True, exist_ok=True)
    qdir = checked(str(state / args.queue_id))
    journal = qdir / "experiment_status.json"
    qdir.mkdir(exist_ok=args.resume)
    with exclusive(qdir / "queue.lock"):
        if args.resume:
            require(journal.is_file(), "queue ID has no prior journal")
            doc = read(journal)
            require(doc["plan_sha256"] == plan["sha256"] and doc["queue_id"] == args.queue_id,
                    "changed plan or wrong queue ID: regenerate with fresh outputs and a new queue ID")
        else:
            doc = {"queue_id": args.queue_id, "plan_sha256": plan["sha256"], "profile": plan["profile"],
                   "created": now(), "tasks": {i: {"status": "pending"} for i in tasks}}
        rows = doc["tasks"]
        require(rows.keys() == tasks.keys(), "journal/plan registry mismatch")
        def save():
            doc["updated"] = now()
            atomic(journal, doc)
        # An unclean parent exit must not silently resume a possibly-live trainer.
        for tid, r in rows.items():
            if r["status"] == "running":
                r.update(status="interrupted", reason=f"unclean stop, inspect child PID {r.get('child_pid')} and descendants")
                save()
                raise SystemStop(r["reason"])
        verified, fatal = {}, None
        needed = set(chosen)
        for tid in reversed(tasks):
            if tid in needed:
                needed.update(tasks[tid]["deps"])
                needed.update(tasks[tid].get("report_for", []))
        doc["selection"] = sorted(chosen)
        save()
        for tid, t in tasks.items():
            row = rows[tid]
            old = row["status"]
            if tid not in needed or tid not in chosen and old != "completed":
                if old in ("pending", "skipped"):
                    row.update(status="skipped", reason="not selected; no implicit dependency launch")
                save()
                continue
            try:
                require(not fatal, f"queue stopped: {fatal}")
                require("unavailable" not in t, t.get("unavailable", ""))
                missing = [p for p in t["deps"] if p not in verified]
                require(not missing, "missing verified dependencies: " + "; ".join(
                    f"{p}: {pscommand(tasks[p]['argv'])}" for p in missing))
                sig = signatures(t, verified)
                command = t
                if "report_for" in t:
                    sig["report"] = report_context(t, tasks, rows, verified)
                    argv = sig["report"]["argv"]
                    print(json.dumps({"id": tid, "effective_argv": argv, "powershell": pscommand(argv)},
                                     ensure_ascii=True))
                    command = dict(t, argv=argv)
                if old == "completed":
                    receipt = row["receipt"]
                    out = outputs(t,first=False)
                    require(receipt["signature"] == seal({"context": sig, "outputs": out}),
                            "completed result no longer matches content/config/parents; choose fresh outputs")
                    require(receipt["outputs"] == out, "receipt output digest mismatch")
                    verified[tid] = receipt
                    continue
                require(old not in ("failed", "interrupted") and not row.get("run_id"),
                        "prior attempt retained; replan with a new queue ID and fresh outputs")
                for p in t["outputs"]:
                    require(not checked(p).exists(), f"refuse existing output (not a receipt): {p}")
                run_id = uuid.uuid4().hex
                rd = qdir / run_id
                rd.mkdir()
                row.update(status="running", start=now(), run_id=run_id, argv=command["argv"], cwd=t["cwd"],
                           stdout=str(rd / "stdout.log"), stderr=str(rd / "stderr.log"), context=sig)
                row.pop("reason", None)
                save()
                code = execute(command, rd, row, save)
                row.update(returncode=code, end=now())
                if code and deployment_failure(rd, code):
                    raise SystemStop(f"deployment/disk error, return code {code}; inspect {rd}")
                # Native reporter can publish a valid diagnostic artifact yet signal
                # that required science is incomplete. Preserve both facts.
                report_only_partial=(code==3 and "report_for" in t and "delivery" in t and
                    read(checked(t["outputs"][0])/"experiment_status.json").get("status") in ("partial","failed"))
                require(code == 0 or report_only_partial, f"native process returned {code}")
                post = signatures(t, verified)
                if "report_for" in t:
                    post["report"] = report_context(t, tasks, rows, verified)
                require(sig == post, "inputs/source changed during execution")
                out = outputs(t)
                receipt = {"outputs": out, "signature": seal({"context": sig, "outputs": out})}
                verified[tid] = receipt
                row.update(status="completed", receipt=receipt)
            except KeyboardInterrupt:
                row.update(status="interrupted", reason="operator interruption; inspect child PID and logs", end=now())
                save()
                return 130
            except (Problem, OSError, KeyError) as e:
                if isinstance(e, (SystemStop, OSError)):
                    fatal = str(e)
                # Preserve the original failure/interrupt and its logs.
                if old not in ("failed", "interrupted"):
                    row.update(status="failed" if row.get("run_id") else "blocked", reason=str(e), end=now())
                    if isinstance(e,ArtifactProblem):
                        row["failure_kind"]="failed_artifact"
                print(f"{tid}: {e}", file=sys.stderr)
            finally:
                save()
        report_failures = {i for t in tasks.values() if t["id"] in chosen
                           for i in t.get("report_for", [])
                           if not tasks[i]["optional"] and (i not in verified or failed_ancestors(i,tasks,rows))}
        doc["report_failures"]={i:failed_ancestors(i,tasks,rows) for i in sorted(report_failures)}
        doc["report_generated"]={i:rows[i]["status"]=="completed" for i in chosen if "report_for" in tasks[i]}
        selected_failed=any(rows[i]["status"]!="completed" for i in chosen)
        doc["partial"] = bool(report_failures) or selected_failed
        save()
        # Report-only generic plans may intentionally have no attempted experiments.
        # A real reported upstream failure never turns green, even across invocations.
        return int(selected_failed or any(doc["report_failures"].values()) or
                   bool(report_failures) and any("delivery" in tasks[i] for i in doc["report_generated"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, help="trusted local signed plan")
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--queue-id")
    parser.add_argument("--profile", choices=["smoke", "development", "full"])
    parser.add_argument("--stage")
    parser.add_argument("--only", help="comma-separated exact stage or task IDs")
    parser.add_argument("--group", help="comma-separated exact groups")
    parser.add_argument("--from", dest="start")
    parser.add_argument("--until")
    for key in ("dry-run", "resume", "include-optional", "with-deps"):
        parser.add_argument("--" + key, action="store_true")
    args = parser.parse_args(argv)
    if args.plan is None:
        parser.print_help()
        return 0 if not (argv if argv is not None else sys.argv[1:]) else 2
    try:
        plan_path = checked(str(args.plan.absolute()))
        state = checked(str(args.state_root.absolute())) if args.state_root else None
        plan = read(plan_path)
        tasks = validate(plan, plan_path, state)
        require(not args.profile or args.profile == plan["profile"], "requested profile differs from plan")
        chosen = choose(tasks, args)
        preview(tasks, chosen)
        if args.dry_run:
            return 0
        require(state is not None and token(args.queue_id), "specify --state-root and --queue-id, or --dry-run")
        if args.resume:
            require((state / args.queue_id / "experiment_status.json").is_file(), "unknown queue ID")
        return run(plan, tasks, chosen, args, state)
    except (Problem, OSError, KeyError, TypeError, ValueError) as e:
        print(f"queue refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
