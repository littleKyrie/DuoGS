"""Explicit D004 interventions. Never relax the ordinary checkpoint resume contract."""
from pathlib import Path

from .inputs import digest, dump, load, output_path, provenance, sha

MOTION = ("A-safe", "Robust", "V+res", "G", "D", "X")
BINDING = ("A", "G", "D", "X", "D-same", "U", "Add")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate(exp, stage, mode, spec, config, resume, boundary):
    require(mode == "A-safe" and resume is None and boundary is None,
            "Interventions require A-safe, continuous execution (no automatic model resume)")
    require(spec.get("time_basis") != "original_frame_index" and config.train.relocation is False
            and config.train.losses["perceptual"] == 0, "Require native cadence, relocation off and no perceptual loss")
    require(config.data.resolution == 2, "D004 Actor4 requires native half-resolution rendering")
    kind = exp["kind"]
    if kind == "motion":
        require(set(exp) == {"kind","group","route"} and stage == "joints" and exp["group"] in MOTION
                and exp["route"] in ("F_M","F_H","F_H+q_count"), "Invalid motion intervention")
        return
    require(stage == "skins" and config.skins.strategy == "local_anchor", "Binding needs local-anchor Skins")
    step = config.train.warmup_steps
    require(0 < step < config.train.iterations and step % config.train.checkpoint_every == 0,
            "Set 0 < train.warmup_steps < train.iterations with a checkpoint exactly at warmup_steps")
    if kind == "binding-warmup":
        require(exp == dict(kind=kind, group="A", warmup_step=step), "Use --warmup-step equal to train.warmup_steps")
    else:
        require(kind == "binding-child" and set(exp) == {"kind","group","gate","route","conservative"} and
                exp["group"] in BINDING and exp["gate"] in ("strict","valid","hybrid") and
                exp["route"] in ("F_M","F_H") and type(exp["conservative"]) is bool, "Invalid binding recipe")


def warm_record(warmup):
    root = Path(warmup).resolve(strict=True)
    record = load(root/"run.json")
    sig = record.pop("signature")
    require(digest(record) == sig and record["stage"] == "skins" and record["mode"] == "A-safe",
            "Corrupt/incorrect parent run")
    exp = record["experiment"]
    require(exp.get("kind") == "binding-warmup" and exp.get("group") == "A", "Not a shared A warmup")
    step = exp["warmup_step"]
    require(type(step) is int and step > 0, "Invalid warmup boundary")
    checkpoint = root/"stage2"/"checkpoints"/f"step_{step:06d}.pt"
    seal = load(root/"warmup.json")
    require(seal == dict(format="v2-common-warmup/1", step=step, signature=sig, sha256=sha(checkpoint)),
            "Wrong or incomplete common warmup; rerun binding-warmup into a fresh output")
    return record, sig, checkpoint, seal


def branch_parents(exp, signed, warmup, field, archive):
    if exp["kind"] != "binding-child":
        require(warmup is None and field is None, "Unexpected branch dependencies")
        return dict(exp), None
    parent, sig, ck, seal = warm_record(warmup)
    # The intervention is outside TrainConfig. Everything else, including the
    # exact code/config bytes, seeds, data, archive, optimizers and schedule,
    # must equal the parent recipe. Never rewrite the parent checkpoint.
    require({k:v for k,v in parent.items() if k != "experiment"} == signed,
            "Parent differs in data, code, configuration, archive, environment or schedule")
    index = Path(field).resolve(strict=True)/"index.json"
    index_hash = sha(index)
    receipt = load(index.parent/"binding_receipt.json")
    require(receipt == dict(index_sha256=index_hash,warm_sha=seal["sha256"],warm_signature=sig,
                            inputs=signed["inputs"],archive=signed["archive"],route=exp["route"]),
            "Binding-field receipt mismatches the exact warmup/data/route; rerun binding-field")
    return dict(exp, warm_sha=seal["sha256"], warm_signature=sig, field_index=index_hash), (ck, sig, index.parent)


def load_warm_bytes(path,expected_sha):
    # Decode exactly the hashed bytes, never re-open the signed path inside torch.load.
    from hashlib import sha256
    from io import BytesIO
    import torch

    data=Path(path).read_bytes()
    require(sha256(data).hexdigest()==expected_sha,"Parent checkpoint bytes differ from signed warmup")
    return torch.load(BytesIO(data),map_location="cpu",weights_only=True)


def parent_loader(sig,expected_sha):
    from DualRep_Dual.training_resume import skin_resume
    from .training import bind, header
    def read_parent(path):
        payload = load_warm_bytes(path,expected_sha)
        header("skins", sig, payload)
        return None, payload
    class Parent(skin_resume.SkinTrainingResume):
        _load = bind(skin_resume.SkinTrainingResume._load, read_resume=read_parent)

        def validate_header(self,payload):
            header("skins",sig,payload)
    return Parent()


def collect_field(inputs,config_path,archive,warmup,out,route):
    from .training import config_chain, environment
    from .trajectory import CachedTrajectory
    from .binding_evidence import collect
    from DualRep_Dual.utils.config import load_config
    from DualRep_Dual.training_resume.skin_resume import training_signature

    from .actor4_contract import protected_paths, verified
    extra = protected_paths(inputs)
    chain = config_chain(config_path)
    dst = output_path(out,inputs,*extra,*chain,archive,warmup)
    record,sig,ck,seal = warm_record(warmup)
    m = verified(inputs)
    require(protected_paths(inputs,m)==extra, "Actor4 protected roots changed during verification")
    require(record["inputs"] == digest(m) and record["archive"] == sha(Path(archive)/"index.json")
            and record["configuration_files"] == {str(p):sha(p) for p in chain}
            and record["code"] == provenance() and record["env"] == environment(), "Field parent and runtime differ")
    cfg = load_config(overrides=record["config"])
    cfg.train.seed = m["streams"]["skins_seed"]
    traj = CachedTrajectory(archive,record["cache_mib"]*1024**2,cfg.skins.keyframe_stride)
    traj.verify_integrity()
    model,_,payload = parent_loader(sig,seal["sha256"]).load_training_model(ck,traj,cfg.train.device,cfg)
    require(payload["step"] == seal["step"] and payload["training_signature"] == training_signature(cfg)
            and Path(payload["v2_run_root"]).resolve() == Path(warmup).resolve(), "Unexpected warmup payload")
    del payload
    collect(inputs,archive,ck,model,cfg,traj,dst,m,route,expected_warm_sha=seal["sha256"])
    traj.verify_integrity()
    require(sha(ck)==seal["sha256"], "Warmup changed while extracting evidence")
    dump(dst/"binding_receipt.json",dict(index_sha256=sha(dst/"index.json"),warm_sha=seal["sha256"],
         warm_signature=sig,inputs=record["inputs"],archive=record["archive"],route=route))


def skins_dispatch(config,m,run,signature,archive,traj,Dataset,init_rng,Recovery,exp,parents):
    from DualRep_Dual.skins import trainer
    from .training import bind
    import time

    tic = time.perf_counter()
    if exp["kind"] == "binding-warmup":
        step = exp["warmup_step"]

        class WarmupComplete(Exception):
            pass

        class Warm(Recovery):
            def save(self,path,ctx):
                super().save(path,ctx)
                if ctx.step == step:
                    dump(run/"warmup.json", dict(format="v2-common-warmup/1",step=step,signature=signature,sha256=sha(path)))
                    raise WarmupComplete

        train = bind(trainer.train_skins, StreamingDataset=Dataset, SkinTrainingResume=Warm, seed_rng=init_rng)
        try:
            train(config,traj,run,record_vram=True)
        except WarmupComplete:
            pass
        else:
            raise RuntimeError("Common warmup did not reach its exact boundary")
    else:
        from .binding_runtime import BindingRuntime
        ck,sig,evidence = parents
        runtime = BindingRuntime(evidence,exp["group"],exp["gate"],run,config,traj,inputs_hash=digest(m),
                                 warm_sha=exp["warm_sha"],expected_field_index=exp["field_index"],route=exp["route"],
                                 conservative=exp["conservative"])
        parent = parent_loader(sig,exp["warm_sha"])
        class Branch(Recovery):
            def load_training_model(self,path,trajectory,device,expected_config):
                require(Path(path) == ck and sha(ck) == exp["warm_sha"], "Parent changed before restore")
                model,cfg,payload=parent.load_training_model(ck,trajectory,device,expected_config)
                require(payload["step"]==config.train.warmup_steps and
                        Path(payload["v2_run_root"]).resolve()==ck.parents[2], "Unexpected warmup step/origin")
                runtime.attach(model)
                model.position.offset.register_post_accumulate_grad_hook(lambda _: runtime.post_backward(model))
                return model,cfg,payload

            def restore_state(self,payload,ctx):
                # Parent validator is used ONLY for the one explicitly declared
                # common checkpoint. New saves always use the child signature.
                return parent.restore_state(payload,ctx)

        def regularize(model,state,time,neighbor):
            return runtime.regularize(model,state,time,neighbor,trainer.regularization_losses)
        train=bind(trainer.train_skins,StreamingDataset=Dataset,SkinTrainingResume=Branch,seed_rng=init_rng,
                   regularization_losses=regularize)
        train(config,traj,run,resume_checkpoint=ck,record_vram=True)
    dump(run/"cache.json",dict(hits=traj.cache.hits,disk_reads=traj.cache.reads,peak_frame_bytes=traj.cache.peak,
                              verified_read_seconds=traj.cache.read_seconds,stage_seconds=time.perf_counter()-tic))
