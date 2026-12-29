"""V3-only isolated Stage-1 entry, preserving legacy source/signature bytes."""
import argparse
import random
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from DualRep_Dual.joints import training_loop as loop
from DualRep_Dual.training_resume.joint_resume import JointTrainingResume
from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.io import atomic_json, file_hash


def read_blender_uint8(path, white_background, eval, extension=".png", load_frame_id=-1, ply_path=None, no_image=False):
    """Delegate camera calibration to native metadata-only parser, but never roundtrip RGB via int8."""
    from scene.dataset_readers import readCamerasFromTransforms, fetchPly, SceneInfo, getNerfppNorm
    from PIL import Image
    if eval:raise ValueError("V3 Stage-1 accepts only the physical training split")
    cameras=readCamerasFromTransforms(path,"transforms.json",white_background,extension,load_frame_id,no_image=True)
    if not no_image:
        loaded=[]
        for c in cameras:
            with Image.open(c.image_path) as original:
                rgb=np.asarray(original.convert("RGB"),dtype=np.uint8)
                if rgb.shape!=(c.height,c.width,3):raise ValueError("Image dimensions disagree with camera metadata")
                image=Image.fromarray(rgb.copy())
            loaded.append(c._replace(image=image))
        cameras=loaded
    ply=Path(ply_path) if ply_path is not None else Path(path)/"points3d.ply"
    if not ply.is_file():raise FileNotFoundError(ply)
    return SceneInfo(point_cloud=fetchPly(str(ply)),train_cameras=cameras,test_cameras=[],
                     nerf_normalization=getNerfppNorm(cameras),ply_path=str(ply))


@contextmanager
def safe_reader():
    from scene import sceneLoadTypeCallbacks
    old=sceneLoadTypeCallbacks["Blender"];sceneLoadTypeCallbacks["Blender"]=read_blender_uint8
    try:yield
    finally:sceneLoadTypeCallbacks["Blender"]=old


class SmokeComplete(Exception):pass


def smoke_source(c):
    """Permit synthetic fixtures only below OS temp, never in a real result tree."""
    from DualRep_Dual.v3.dataset import N3_NAMES
    src=Path(c.data.source_path).resolve()
    if (Path(tempfile.gettempdir()).resolve() not in src.parents or c.data.format!="transforms" or c.data.eval
        or c.data.allow_random_init or Path(c.data.ply_path).resolve()!=src/"points3d.ply"):
        raise ValueError("Smoke without a seal requires an isolated, explicitly initialized transforms fixture")
    frames=json.loads((src/"transforms.json").read_text())["frames"]
    if len(frames)!=4 or {d["file_path"] for d in frames}!={n+".png" for n in N3_NAMES}:raise ValueError("Invalid smoke camera set")
    return dict(sha256=None,placement_fingerprint=None)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--smoke-two-steps",action="store_true",help="Temporary two actual optimizer updates; never produces a formal parent")
    args = parser.parse_args(argv)
    c, out = load_config(args.config), args.run
    if not c.train.v3_protocol or not c.data.ply_path or c.data.eval or c.joints.extra_args:
        raise ValueError("Requires a sealed V3 training-only source with explicit initialization")
    from DualRep_Dual.v3.dataset import verify_train_paths,require_current_initialization
    prep=Path(c.data.source_path).parent
    if args.smoke_two_steps and (args.resume or Path(tempfile.gettempdir()).resolve() not in out.resolve().parents or out.exists()):
        raise ValueError("Smoke requires a new OS temporary run directory and no resume")
    seal=smoke_source(c) if args.smoke_two_steps and not (prep/"train_seal.json").exists() else verify_train_paths(prep,c.data)
    if not args.smoke_two_steps:require_current_initialization(seal)
    if c.joints.iterations!=30000 or c.joints.subseq_iters!=6000 or c.joints.joint_gs_num!=15000 or c.joints.graph_k!=8:
        raise ValueError('Wrong V3 Stage1 budget')
    # Only change the locally imported functions in this private worker process.
    original_safe, original_factory = loop.safe_state, loop.ModelParams
    def seed_all(silent):
        original_safe(silent)
        random.seed(c.train.seed)
        np.random.seed(c.train.seed)
        torch.manual_seed(c.train.seed)
        torch.cuda.manual_seed_all(c.train.seed)
    def make_model_params(parser):
        params = original_factory(parser)
        parser.set_defaults(white_background=c.data.white_background)
        return params
    smoke_updates=[]
    class SmokeProbe(JointTrainingResume):
        def after_iteration(self,model,scene,opt,pipe,graph,warp,frame,iteration,stack,ema):
            steps=[int(v['step']) for v in model.optimizer.state.values() if 'step' in v]
            if not steps or min(steps)!=iteration or not np.isfinite(ema):
                raise ValueError("Stage-1 native GPU update/EMA not verified")
            smoke_updates.append(dict(iteration=iteration,frame=frame,optimizer_step=min(steps),loss_ema=float(ema)))
            if iteration==2:raise SmokeComplete
    def recovery(joint_args):
        joint_args.v3_root_seed = c.train.seed
        joint_args.v3_stage1_script = file_hash(Path(__file__))
        return (SmokeProbe if args.smoke_two_steps else JointTrainingResume)(joint_args, out/"stage1/checkpoints", c.joints.checkpoint_every, args.resume)
    track = out/"stage1/track"
    if not args.resume and (track/"ckt").is_dir():
        raise FileExistsError("Existing tracking output requires --resume")
    from DualRep_Dual.utils.data import StreamingDataset
    dataset = StreamingDataset(c.data)
    dataset.validate_images()
    manifest = dict(seed=c.train.seed,joint_rng_seed=c.train.seed,white_background=c.data.white_background,
                    training_seal=seal["sha256"],placement_fingerprint=seal['placement_fingerprint'],initialization=dict(sha256=file_hash(c.data.ply_path)),data=c.state()["data"])
    source, ply = c.data.source_path, c.data.ply_path
    if c.skins.position.get("background_slots"):
        from DualRep_Dual.v3.static_split import prepare_split
        split, report = prepare_split(c, out, seal)
        source, ply = str(split), str(split / "points3d.ply")
        manifest.update(split=report, initialization=dict(sha256=file_hash(ply)))
    index = out/"stage1/manifest.json"
    if index.exists():
        if json.loads(index.read_text()) != manifest:
            raise ValueError("Changed parent manifest")
    else:
        atomic_json(index,manifest)
    loop.safe_state,loop.ModelParams=seed_all,make_model_params
    loop._joint_checkpoint_factory=recovery
    try:
        with safe_reader():loop.main(["--source_path",source,"--model_path",str(out/"stage1"),"--motion_folder",str(track),
                   "--frame_st",str(c.data.frame_st),"--frame_ed",str(c.data.frame_ed),"--frame_step","1",
                   "--resolution",str(c.data.resolution),"--data_device","cpu","--sh_degree","3",
                   "--iterations",str(c.joints.iterations),"--subseq_iters",str(c.joints.subseq_iters),
                   "--joint_gs_num",str(c.joints.joint_gs_num),"--ply_path",ply,"--test_iterations","-1"])
    except SmokeComplete:
        atomic_json(out/"smoke.json",dict(formal_parent=False,updates=smoke_updates,device=torch.cuda.get_device_name()))
        return
    finally:
        loop.safe_state, loop.ModelParams = original_safe,original_factory
        del loop._joint_checkpoint_factory
    from DualRep_Dual.joints.joint_archive import build_joint_archive
    build_joint_archive(track/"ckt",out/"stage1/joints",c.data.frames,c.data.fps,c.joints.graph_k,
                        metadata=dict(data=c.state()["data"],joint_training=manifest),
                        existing_archive_policy="reuse_or_rebuild" if args.resume else "error")


if __name__ == "__main__":
    main()
