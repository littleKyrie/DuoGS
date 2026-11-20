"""Complete joints-loop state at safe iteration/frame boundaries; no CUDA imports."""
import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from DualRep_Dual.training_resume.base import TrainingResume
from DualRep_Dual.training_resume.dispatch import JOINT_FORMAT, read_resume
from DualRep_Dual.training_resume.state_utils import capture_rng, cpu_state, restore_rng
from DualRep_Dual.utils.io import PROJECT_ROOT, file_hash, object_hash


FORMAT = JOINT_FORMAT


def argument_signature(args):
    excluded = {"model_path", "motion_folder", "ply_path", "quiet"}
    values = {k: v for k, v in vars(args).items() if k not in excluded}
    values["source_path"] = str(Path(args.source_path).resolve())
    return object_hash(values)


SIGNATURE_INPUTS = [
    "DualRep_Dual/joints/training_loop.py", "arguments/__init__.py", "scene/gaussian_model.py",
    "scene/__init__.py", "scene/dataset_readers.py", "scene/cameras.py", "utils/graph_utils.py",
    "utils/warp_utils.py", "utils/general_utils.py", "utils/camera_utils.py", "utils/loss_utils.py",
    "gaussian_renderer/__init__.py", "DualRep_Dual/joints/stage1.py", "DualRep_Dual/joints/trainer.py",
    "DualRep_Dual/utils/io.py", "DualRep_Dual/training_resume/__init__.py", "DualRep_Dual/training_resume/base.py",
    "DualRep_Dual/training_resume/dispatch.py", "DualRep_Dual/training_resume/state_utils.py",
    "DualRep_Dual/training_resume/joint_resume.py",
]


def code_signature_inputs():
    return {name: file_hash(PROJECT_ROOT / name) for name in SIGNATURE_INPUTS}


def joint_training_code_signature():
    return object_hash(code_signature_inputs())


def dataset_stamp(args):
    """Calibration content hashes and image file identity, without storing input images."""
    source = Path(args.source_path).resolve()
    calibration = {}
    for relative in ("transforms.json", "sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/cameras.txt",
                     "sparse/0/images.txt", "colmap/sparse/0/cameras.bin", "colmap/sparse/0/images.bin",
                     "colmap/sparse/0/cameras.txt", "colmap/sparse/0/images.txt"):
        path = source/relative
        if path.is_file():
            calibration[relative] = file_hash(path)
    images = []
    for f in range(args.frame_st, args.frame_ed, args.frame_step):
        directory = source/str(f)
        if not directory.is_dir():
            raise FileNotFoundError("Missing source frame directory: " + str(directory))
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            stat = path.stat()
            images.append((path.relative_to(source).as_posix(), stat.st_size, stat.st_mtime_ns))
    return object_hash(dict(calibration=calibration, images=images))


def move_state(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {k: move_state(v, device) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(move_state(v, device) for v in value)
    return copy.deepcopy(value)


def capture_gaussian(model):
    return dict(capture=cpu_state(model.capture()),
                extras={name: cpu_state(getattr(model, name)) for name in ("kernel_sum", "last_frame_points")
                        if hasattr(model, name)})


def restore_gaussian(model, saved, opt, device):
    values = list(saved["capture"])
    if len(values) != 12:
        raise ValueError("Unsupported DuoGS GaussianModel.capture layout")
    for index in range(1, 7):
        # capture stores CPU copies; restore() expects actual trainable leaf parameters.
        values[index] = nn.Parameter(values[index].to(device).clone(), requires_grad=True)
    for index in (7, 8, 9):
        values[index] = values[index].to(device).clone()
    model.restore(tuple(values), opt)
    for name, value in saved["extras"].items():
        setattr(model, name, move_state(value, device))


def _camera_names(cameras):
    names = [str(camera.image_name) for camera in cameras]
    if len(names) != len(set(names)):
        raise ValueError("Checkpoint sampling requires unique camera image_name values")
    return names


def camera_state(scene, stack):
    return dict(train=_camera_names(scene.getTrainCameras()), test=_camera_names(scene.getTestCameras()),
                remaining=None if stack is None else _camera_names(stack))


def restore_cameras(scene, saved):
    for split, cameras in (("train", scene.getTrainCameras()), ("test", scene.getTestCameras())):
        lookup = dict(zip(_camera_names(cameras), cameras))
        if set(lookup) != set(saved[split]) or len(lookup) != len(saved[split]):
            raise ValueError("Camera set differs from checkpoint")
        cameras[:] = [lookup[name] for name in saved[split]]
    lookup = {str(c.image_name): c for c in scene.getTrainCameras()}
    remaining = saved["remaining"]
    if remaining is not None and (len(remaining) != len(set(remaining)) or not set(remaining) <= set(lookup)):
        raise ValueError("Invalid saved camera sampling stack")
    return None if remaining is None else [lookup[name] for name in remaining]


def validate_completed(payload, target_motion, copy_prefix=False):
    """Verify/reuse prefix; branching copies only matching owned PLY files to an empty target."""
    import shutil
    target_motion = Path(target_motion).resolve()
    source_motion = Path(payload["motion_folder"])
    completed = payload["completed"]
    allowed = {f"point_cloud_{int(record['frame'])}.ply" for record in completed}
    if payload["phase"] == "in_frame":
        allowed.add(f"point_cloud_{payload['frame']}.ply")
    ckt = target_motion/"ckt"
    if ckt.exists():
        unknown = [p.name for p in ckt.iterdir() if p.is_file() and p.name not in allowed]
        if unknown:
            raise ValueError("Target contains results newer than this checkpoint; branch to a new -m directory")
    for record in completed:
        filename = f"point_cloud_{int(record['frame'])}.ply"
        path = ckt/filename
        if not path.exists() and copy_prefix:
            source = source_motion/"ckt"/filename
            if not source.is_file() or file_hash(source) != record["sha256"]:
                raise ValueError("Completed source PLY is missing or changed: " + filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, path)
        if not path.is_file() or file_hash(path) != record["sha256"]:
            raise ValueError("Completed PLY checksum mismatch: " + filename)


@dataclass
class JointCaptureContext:
    model: object
    scene: object
    opt: object
    pipe: object
    graph: object
    warp: object
    frame: int
    iteration: int
    stack: object
    ema: float
    phase: str


@dataclass
class JointRestoreContext:
    model: object
    scene: object
    opt: object
    pipe: object


class JointTrainingResume(TrainingResume):
    stage = "stage1"
    checkpoint_format = FORMAT

    def __init__(self, args, directory, every=1000, resume_checkpoint=None):
        if args.training_mode != 1 or every < 1:
            raise ValueError("Full joints checkpoints require training_mode=1 and a positive checkpoint interval")
        self.args, self.directory, self.every = args, Path(directory).resolve(), int(every)
        self.signature = argument_signature(args)
        self.code_signature = joint_training_code_signature()
        self.data_signature = dataset_stamp(args)
        self.initial_ply = str(Path(args.ply_path).resolve())
        self.initial_hash = file_hash(self.initial_ply)
        self.payload, self.completed = None, []
        if resume_checkpoint:
            _, payload = read_resume(resume_checkpoint)
            self.validate_state(payload, args)
            self.payload, self.completed = payload, list(payload["completed"])

    def validate_state(self, payload, context):
        self.validate_header(payload)
        required = {"argument_signature", "code_signature", "data_signature", "initial_hash", "torch_version",
                    "frame", "phase", "completed", "gaussian", "graph", "warp", "rng", "cameras",
                    "pipe", "iteration", "total_iterations", "ema_loss", "initial_ply", "motion_folder"}
        if not required <= payload.keys():
            raise ValueError("Incomplete joints training checkpoint")
        if (payload["argument_signature"] != self.signature or payload["code_signature"] != self.code_signature
                or payload["data_signature"] != self.data_signature or payload["initial_hash"] != self.initial_hash
                or payload["torch_version"] != str(torch.__version__)):
            raise ValueError("Stage1 resume arguments/code/data/PyTorch differ from checkpoint")
        frames = list(range(context.frame_st, context.frame_ed, context.frame_step))
        if payload["frame"] not in frames or payload["phase"] not in ("in_frame", "frame_complete"):
            raise ValueError("Invalid stage1 checkpoint progress")
        prefix = frames[:frames.index(payload["frame"])+int(payload["phase"] == "frame_complete")]
        if [r["frame"] for r in payload["completed"]] != prefix:
            raise ValueError("Stage1 completed-frame prefix is inconsistent")
        validate_completed(payload, context.motion_folder)

    def skip_frame(self, frame):
        if self.payload is None:
            return False
        return frame < self.payload["frame"] or (frame == self.payload["frame"] and self.payload["phase"] == "frame_complete")

    def restore_context(self, graph, warp, device):
        if self.payload is None:
            return
        vars(graph).clear()
        vars(graph).update(move_state(self.payload["graph"], device))
        vars(warp).clear()
        vars(warp).update(move_state(self.payload["warp"], device))
        if self.payload["phase"] == "frame_complete":
            # The next Scene construction itself consumes RNG (camera shuffling).
            restore_rng(self.payload["rng"])

    def begin_frame(self, model, scene, opt, pipe, graph, warp, frame):
        if self.payload is not None and self.payload["phase"] == "in_frame" and frame == self.payload["frame"]:
            saved = self.payload
            iteration, stack, ema = self.restore_state(saved, JointRestoreContext(model, scene, opt, pipe))
            self.payload = None
            return iteration, stack, ema
        self._save(model, scene, opt, pipe, graph, warp, frame, 0, None, 0.0, "in_frame")
        self.payload = None
        return 0, None, 0.0

    def restore_state(self, payload, context: JointRestoreContext):
        self.validate_header(payload)
        model, scene, opt, pipe = context.model, context.scene, context.opt, context.pipe
        saved = payload
        if saved["total_iterations"] != opt.iterations or not 0 <= saved["iteration"] <= opt.iterations:
            raise ValueError("Stage1 iteration schedule differs from checkpoint")
        restore_gaussian(model, saved["gaussian"], opt, model.get_xyz.device)
        stack = restore_cameras(scene, saved["cameras"])
        vars(pipe).update(saved["pipe"])
        restore_rng(saved["rng"])
        iteration, ema = saved["iteration"], saved["ema_loss"]
        return iteration, stack, ema

    def after_iteration(self, model, scene, opt, pipe, graph, warp, frame, iteration, stack, ema):
        if iteration % self.every == 0 or iteration == opt.iterations:
            self._save(model, scene, opt, pipe, graph, warp, frame, iteration, stack, ema, "in_frame")

    def complete_frame(self, model, scene, opt, pipe, graph, warp, frame):
        ply = Path(self.args.motion_folder)/"ckt"/f"point_cloud_{frame}.ply"
        self.completed.append(dict(frame=frame, sha256=file_hash(ply)))
        self._save(model, scene, opt, pipe, graph, warp, frame, opt.iterations, [], 0.0, "frame_complete")

    def _save(self, model, scene, opt, pipe, graph, warp, frame, iteration, stack, ema, phase):
        self.save(self.directory / "latest.pt", JointCaptureContext(
            model, scene, opt, pipe, graph, warp, frame, iteration, stack, ema, phase))

    def capture_state(self, context: JointCaptureContext):
        model, scene, opt, pipe, graph, warp = (
            context.model, context.scene, context.opt, context.pipe, context.graph, context.warp)
        frame, iteration, stack, ema, phase = (
            context.frame, context.iteration, context.stack, context.ema, context.phase)
        return dict(format=FORMAT, version=1, frame=int(frame), iteration=int(iteration), phase=phase,
            total_iterations=int(opt.iterations), gaussian=capture_gaussian(model), graph=cpu_state(vars(graph)),
            warp=cpu_state(vars(warp)), cameras=camera_state(scene, stack), pipe=cpu_state(vars(pipe)),
            ema_loss=float(ema), rng=cpu_state(capture_rng()), completed=list(self.completed),
            argument_signature=self.signature, code_signature=self.code_signature, data_signature=self.data_signature,
            joint_args=copy.deepcopy(vars(self.args)), initial_ply=self.initial_ply, initial_hash=self.initial_hash,
            motion_folder=str(Path(self.args.motion_folder).resolve()), torch_version=str(torch.__version__))
