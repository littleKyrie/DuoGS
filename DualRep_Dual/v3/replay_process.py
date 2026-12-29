"""Verified local replay launch/termination, including Windows venv launcher shims.

The worker cannot update the GPU before the controller has observed its real process.
No numeric, training, checkpoint, or sampling logic lives here.
"""
import json
import math
import os
import time
from pathlib import Path

from DualRep_Dual.utils.io import atomic_json,file_hash


def handshake_paths(receipt):
    return receipt.with_suffix(".start.json"),receipt.with_suffix(".go.json")


def validate_start(ready,grant,launcher_pid,invocation):
    if ready["worker_id"]!=invocation or grant["worker_id"]!=invocation or ready["pid"]!=grant["worker_pid"] or ready["ppid"]!=grant["worker_ppid"]:
        raise ValueError("Worker start handshake identity mismatch")
    chain=grant["chain"];pids=[r["pid"] for r in chain]
    if (not chain or any(type(n) is not int or n<=0 for n in pids) or len(set(pids))!=len(pids)
            or pids[0]!=ready["pid"] or pids[-1]!=launcher_pid or grant["launcher_pid"]!=launcher_pid
            or chain[0]["ppid"]!=ready["ppid"] or chain[-1]["ppid"]!=grant["controller_pid"]):
        raise ValueError("Worker is not the recorded launched process or descendant")
    if grant["platform"]=="nt":
        if len(chain)>32 or any(not isinstance(r["created"],(int,float)) or not math.isfinite(r["created"]) or r["created"]<=0 for r in chain):
            raise ValueError("Missing Windows process instance identity")
        if any(a["ppid"]!=b["pid"] or a["created"]<b["created"] for a,b in zip(chain,chain[1:])):
            raise ValueError("Invalid Windows process ancestry")
    elif grant["platform"]=="posix":
        if len(chain)!=1 or chain[0]["created"] is not None:raise ValueError("Expected direct POSIX worker process")
    else:raise ValueError("Unknown replay process platform")
    return True


def worker_handshake(receipt,invocation,timeout=120):
    ready,go=handshake_paths(receipt)
    if ready.exists() or go.exists() or receipt.exists():raise ValueError("Duplicate replay invocation")
    body=dict(worker_id=invocation,pid=os.getpid(),ppid=os.getppid())
    atomic_json(ready,body)
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if go.exists():
            grant=json.loads(go.read_text())
            validate_start(body,grant,grant["launcher_pid"],invocation)
            if grant["ready_sha"]!=file_hash(ready) or grant["platform"]!=os.name:raise ValueError("Invalid controller start permission")
            return dict(ready_sha=file_hash(ready),grant_sha=file_hash(go))
        time.sleep(.05)
    raise RuntimeError("Controller did not authorize the worker; no updates started")


def observe(proc,ready):
    if proc.poll() is not None:raise ValueError("Launcher exited before worker identity check")
    pid=ready["pid"]
    if os.name=="nt":
        import psutil
        chain=[];seen=set();p=psutil.Process(pid)
        if ready["worker_id"] not in p.cmdline():raise ValueError("Actual worker invocation is not the launched command")
        while True:
            row=dict(pid=p.pid,ppid=p.ppid(),created=p.create_time())
            if p.pid in seen or len(chain)>=32:raise ValueError("Unexpected process ancestry")
            seen.add(p.pid);chain.append(row)
            if p.pid==proc.pid:break
            p=p.parent()
            if p is None:raise ValueError("Worker not descended from this launcher")
    else:
        chain=[dict(pid=proc.pid,ppid=os.getpid(),created=None)]
    grant=dict(worker_id=ready["worker_id"],worker_pid=pid,worker_ppid=ready["ppid"],launcher_pid=proc.pid,
              controller_pid=os.getpid(),platform=os.name,chain=chain)
    validate_start(ready,grant,proc.pid,ready["worker_id"])
    return grant


def authorize_worker(proc,receipt,invocation,timeout=120):
    ready,go=handshake_paths(receipt);deadline=time.monotonic()+timeout
    while time.monotonic()<deadline and proc.poll() is None:
        if ready.exists():
            body=json.loads(ready.read_text())
            if body["worker_id"]!=invocation or go.exists():raise ValueError("Unexpected worker start handshake")
            grant=observe(proc,body);grant["ready_sha"]=file_hash(ready);atomic_json(go,grant)
            return body,grant
        time.sleep(.05)
    raise RuntimeError("No actual worker handshake")


def worker_absent(proc,grant):
    if grant["platform"]=="nt":
        import psutil
        row=grant["chain"][0]
        try:return psutil.Process(row["pid"]).create_time()!=row["created"]
        except psutil.NoSuchProcess:return True
    return proc.poll() is not None


def finish_worker(proc,ready,grant,force):
    kind="controller_kill" if force else "normal";before=None
    if force:
        before=observe(proc,ready)["chain"]
        if before!=grant["chain"]:raise ValueError("Worker process instance changed before termination")
        if os.name=="nt":
            import psutil
            worker=psutil.Process(ready["pid"])
            if worker.create_time()!=before[0]["created"] or worker.children(recursive=True):
                raise ValueError("Do not terminate a different or non-leaf process")
            worker.kill()  # exactly the observed CPython worker, never all Python processes
            worker_exit=worker.wait(timeout=30)
            launcher_exit=proc.wait(timeout=30)
        else:
            proc.kill();worker_exit=launcher_exit=proc.wait(timeout=30)
    else:
        launcher_exit=proc.wait(timeout=900);worker_exit=launcher_exit
    gone=worker_absent(proc,grant)
    if not gone or (force and launcher_exit==0) or (not force and launcher_exit!=0):
        raise RuntimeError("Unexpected actual worker/launcher terminal state")
    return dict(kind=kind,worker_pid=ready["pid"],launcher_pid=proc.pid,worker_absent=gone,
                launcher_exit=launcher_exit,worker_exit=worker_exit,observed_before_kill=before)


def abort_worker(proc,ready=None,grant=None):
    # Exceptional cleanup only. The immutable observed PID + creation time prevents PID reuse
    # from affecting unrelated work. A not-yet-authorized child times out without GPU updates.
    if grant is not None and os.name=="nt" and not worker_absent(proc,grant):
        import psutil
        row=grant["chain"][0]
        p=psutil.Process(row["pid"])
        if p.create_time()==row["created"] and ready["worker_id"] in p.cmdline() and not p.children(recursive=True):
            p.kill();p.wait(timeout=30)
    if proc.poll() is None:proc.kill();proc.wait(timeout=30)
