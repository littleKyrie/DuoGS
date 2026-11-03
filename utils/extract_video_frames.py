"""Extract synchronized multi-view videos into frame-directory RGB datasets."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class VideoInfo:
    path: Path
    fps: float
    width: int
    height: int
    frame_count: int


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ("true", "1", "yes", "on"):
        return True
    if value.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Expected true/false, yes/no, or 1/0")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("-i", "--input", type=Path, required=True, help="Directory containing one video per camera")
    result.add_argument("-o", "--output", type=lambda value: Path(value) if value.strip() else PROJECT_ROOT / "data" / "test",
                        default=PROJECT_ROOT / "data" / "test",
                        help="Output dataset directory (default: <project>/data/test)")
    result.add_argument("--start", type=int, default=0, help="First source frame, zero-based and inclusive")
    result.add_argument("--end", type=int, required=True, help="Last source frame boundary, exclusive")
    result.add_argument("--mask", type=boolean, nargs="?", const=True, default=False,
                        help="Composite a foreground mask over white (default: false)")
    result.add_argument("--mask-method", "--mask_method", choices=("rembg", "rvm"), default="rembg",
                        help="Automatic mask algorithm, used only with --mask true (default: rembg)")
    result.add_argument("--backend", choices=("auto", "ffmpeg", "opencv"), default="auto")
    result.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable name or full path")
    result.add_argument("--extensions", nargs="+", default=[".mp4"], help="Video suffixes, e.g. .mp4 .mov .avi")
    result.add_argument("--exclude-camera-indices", "--exclude-cameras", dest="exclude_camera_indices",
                        nargs="+", type=int, default=[], metavar="INDEX",
                        help="Exclude 1-based indices in the sorted input video list before inspection")
    result.add_argument("--keep-frame-ids", action="store_true", help="Keep source frame numbers instead of starting at zero")
    result.add_argument("--mask-dir", type=Path,
                        help="Existing grayscale masks: <directory>/<SOURCE_FRAME>/<CAMERA>.png; white is foreground")
    result.add_argument("--mask-model", type=Path,
                        help="Local model file for the selected method; default searches checkpoints and library caches")
    result.add_argument("--mask-device", "--rvm-device", type=mask_device, default="auto",
                        help="auto (GPU first), cpu, cuda, or cuda:N; unavailable GPU falls back to CPU")
    result.add_argument("--rvm-downsample-ratio", type=float,
                        help="RVM internal resize ratio in (0,1]; default limits the coarse-stage long edge to 512")
    result.add_argument("--rvm-warmup", type=int, default=0,
                        help="Process up to this many preceding source frames without saving them (default: 0)")
    return result


def discover_videos(source, extensions):
    suffixes = {"." + suffix.lower().lstrip(".") for suffix in extensions}
    paths = sorted((path for path in source.iterdir() if path.is_file() and path.suffix.lower() in suffixes),
                   key=lambda path: path.name.casefold())
    if not paths:
        raise ValueError("No matching videos found in " + str(source))

    # Camera names must remain unique on case-insensitive filesystems.
    names = [path.stem.casefold() for path in paths]
    if len(names) != len(set(names)):
        raise ValueError("Video stems must be unique; two videos would produce the same camera PNG")
    return paths


def inspect_videos(paths, end, warnings=None):
    import cv2

    videos = []
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("Cannot open video: " + str(path))
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not all(math.isfinite(value) and value > 0 for value in (fps, width, height)):
                raise ValueError("Invalid video dimensions/FPS: " + str(path))
            frame_count = int(count) if math.isfinite(count) and count > 0 else 0
            if frame_count and end > frame_count:
                message = f"{path.name}: requested end={end} exceeds reported {frame_count} frames; treating missing frames as tail loss"
                logging.warning(message)
                if warnings is not None:
                    warnings.append(message)
            videos.append(VideoInfo(path, float(fps), int(width), int(height), frame_count))
        finally:
            capture.release()

    # Continue by decoded frame index under the user's tail-loss assumption.
    if len({video.frame_count for video in videos}) > 1:
        message = "Camera frame counts differ; continuing with tail-loss assumption: " + ", ".join(
            f"{video.path.name}={video.frame_count}" for video in videos)
        logging.warning(message)
        if warnings is not None:
            warnings.append(message)
    if any(not math.isclose(video.fps, videos[0].fps, abs_tol=0.001, rel_tol=0) for video in videos):
        message = "Camera FPS values differ; continuing by frame index for manual synchronization review: " + ", ".join(
            f"{video.path.name}={video.fps:.6f}" for video in videos)
        logging.warning(message)
        if warnings is not None:
            warnings.append(message)
    return videos


def decode_opencv(video, start, end, destination):
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(video.path))
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open video: " + str(video.path))

        # Decode sequentially: approximate keyframe seeks can shift the requested interval.
        for frame in range(end):
            if frame < start:
                if not capture.grab():
                    break
                continue
            ok, bgr = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image.save(destination / f"{frame - start:09d}.png", compress_level=3)
    finally:
        capture.release()


def decode_ffmpeg(video, start, end, destination, executable):
    # Select decoded frame indices; timestamp seeks and FPS filters would change the interval.
    selection = f"select=gte(n\\,{start})*lt(n\\,{end})"
    command = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(video.path), "-map", "0:v:0", "-an", "-vf", selection,
        "-fps_mode", "passthrough", "-frames:v", str(end - start),
        "-pix_fmt", "rgb24", "-start_number", "0", str(destination / "%09d.png")
    ]
    process = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True, encoding="utf-8", errors="replace")
    if process.returncode:
        raise RuntimeError(f"FFmpeg failed for {video.path.name}:\n{process.stderr.strip()}")


MODEL_FILES = {
    "rembg": ("u2net_human_seg.onnx", "u2net.onnx", "u2netp.onnx", "isnet-general-use.onnx", "birefnet-general.onnx"),
    "rvm": ("rvm_mobilenetv3_fp32.torchscript", "rvm_resnet50_fp32.torchscript")
}


def model_search_roots(method):
    # Search only model-specific caches, never the entire user profile or drive.
    home = Path.home()
    torch_home = Path(os.environ.get("TORCH_HOME", str(Path(os.environ.get("XDG_CACHE_HOME", str(home / ".cache"))) / "torch")))
    roots = [PROJECT_ROOT / "checkpoints" / method, PROJECT_ROOT / "checkpoints"]
    if method == "rembg":
        roots.append(Path(os.environ.get("U2NET_HOME", str(Path(os.environ.get("XDG_DATA_HOME", str(home))) / ".u2net"))))
    roots.append(torch_home / "hub" / "checkpoints")
    return list(dict.fromkeys(root.expanduser().resolve() for root in roots))


def resolve_mask_model(method, supplied=None):
    if method not in MODEL_FILES:
        raise ValueError("Unsupported mask method: " + method)
    if supplied is not None:
        path = Path(supplied).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError("--mask-model must point to an existing model file: " + str(path))
        if method == "rembg" and path.name not in MODEL_FILES[method]:
            raise ValueError("Keep the supported rembg filename to select its preprocessing: " + ", ".join(MODEL_FILES[method]))
        if method == "rvm" and path.suffix.lower() != ".torchscript":
            raise ValueError("RVM --mask-model requires an FP32 .torchscript file, not a .pth state dictionary")
        return path

    roots = model_search_roots(method)
    for root in roots:
        if not root.is_dir():
            continue
        for name in MODEL_FILES[method]:
            matches = sorted(path.resolve() for path in root.rglob(name) if path.is_file())
            matches = list(dict.fromkeys(matches))
            if len(matches) > 1:
                raise ValueError("Multiple matching models; select one with --mask-model: " + ", ".join(map(str, matches)))
            if matches:
                return matches[0]
    raise FileNotFoundError("No local " + method + " model found. Supply --mask-model FILE. Searched: " +
                            ", ".join(map(str, roots)) + "; accepted names: " + ", ".join(MODEL_FILES[method]))


def mask_device(value):
    if value in ("auto", "cpu", "cuda") or (value.startswith("cuda:") and value[5:].isascii() and value[5:].isdecimal()):
        return value
    raise argparse.ArgumentTypeError("Use auto, cpu, cuda, or cuda:N for mask inference")


class MaskDevicePolicy:
    """Shared GPU-first selection and explicit CPU recovery for mask backends."""

    def __init__(self, requested="auto"):
        mask_device(requested)
        self.torch = importlib.import_module("torch")
        self.metadata = {"requested_device": requested, "device": "cpu", "fallback_reason": None}
        self.device = self.torch.device("cpu")
        if requested != "cpu":
            if self.torch.cuda.is_available():
                selected = self.torch.device("cuda" if requested == "auto" else requested)
                index = selected.index if selected.index is not None else self.torch.cuda.current_device()
                if index >= self.torch.cuda.device_count():
                    raise ValueError("Mask CUDA device index is outside the available devices")
                self.device = self.torch.device("cuda", index)
                self.metadata["device"] = str(self.device)
            else:
                self.use_cpu("CUDA is unavailable")
        print(f"Mask device: {self.device} (requested: {requested})", flush=True)

    def use_cpu(self, reason):
        self.device = self.torch.device("cpu")
        self.metadata.update(device="cpu", fallback_reason=str(reason))
        print("Mask GPU unavailable; using CPU: " + str(reason), file=sys.stderr, flush=True)

    def run(self, operation):
        # Retry only device/backend failures; malformed models or outputs still fail.
        try:
            return operation()
        except Exception as error:
            message = str(error).lower()
            device_failure = any(word in message for word in (
                "cuda", "cudnn", "cublas", "execution provider", "executionprovider", "cpu ep",
                "out of memory", "memory allocation", "gpu driver", "device-side"
            ))
            if self.device.type != "cuda" or not device_failure:
                raise
            self.use_cpu(error)
            return operation()


class RvmMasker:
    """Reuse one local TorchScript model and four recurrent states per camera."""

    def __init__(self, checkpoint, device="auto", downsample_ratio=None):
        if checkpoint is None or not Path(checkpoint).is_file():
            raise ValueError("RVM requires --mask-model pointing to a local FP32 .torchscript model")
        if downsample_ratio is not None and (not math.isfinite(downsample_ratio) or not 0 < downsample_ratio <= 1):
            raise ValueError("--rvm-downsample-ratio must be in (0,1]")

        # Torch is imported only for active RVM inference; no model code is downloaded.
        self.policy = MaskDevicePolicy(device)
        self.torch = self.policy.torch
        torch = self.torch
        self.checkpoint = Path(checkpoint).resolve()
        try:
            self.model = self.policy.run(lambda: torch.jit.load(str(self.checkpoint), map_location=self.device).eval()
                                         .to(device=self.device, dtype=torch.float32))
        except RuntimeError as error:
            raise RuntimeError("Cannot load RVM model; provide an FP32 TorchScript file, not a .pth state dictionary") from error
        self.model_device = self.device
        self.ratio = downsample_ratio
        self.camera = None
        self.last_frame = None
        self.states = [None] * 4

    @property
    def device(self):
        return self.policy.device

    def __call__(self, image, source_frame, camera):
        import numpy as np
        from PIL import Image

        # Independent cameras cannot share temporal memory.
        if camera != self.camera:
            self.camera = camera
            self.last_frame = None
            self.states = [None] * 4
        if self.last_frame is not None and source_frame != self.last_frame + 1:
            raise ValueError("RVM requires consecutive source frames within each camera")
        torch = self.torch
        pixels = np.array(image.convert("RGB"), copy=True)
        ratio = self.ratio if self.ratio is not None else min(1.0, 512.0 / max(image.size))

        def infer():
            # Preserve the preceding frame's states when recovering the current frame on CPU.
            with torch.inference_mode():
                if self.model_device != self.device:
                    self.model = self.model.to(device=self.device)
                    self.states = [state.to(self.device) if state is not None else None for state in self.states]
                    self.model_device = self.device
                src = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
                src = src.to(device=self.device, dtype=torch.float32).div_(255)
                return self.model(src, *self.states, downsample_ratio=ratio)

        with torch.inference_mode():
            result = self.policy.run(infer)
            if not isinstance(result, (list, tuple)) or len(result) != 6:
                raise RuntimeError("Expected RVM output: foreground, alpha, and four recurrent states")
            alpha = result[1]
            if not isinstance(alpha, torch.Tensor) or tuple(alpha.shape) != (1, 1, image.height, image.width):
                raise RuntimeError("RVM alpha dimensions differ from the input image")
            if not torch.isfinite(alpha).all():
                raise RuntimeError("RVM returned a nonfinite alpha matte")
            if any(not isinstance(state, torch.Tensor) for state in result[2:]):
                raise RuntimeError("RVM returned invalid recurrent states")
            self.states = [state.detach() for state in result[2:]]
            values = alpha[0, 0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        self.last_frame = source_frame
        return Image.fromarray(values)


def create_masker(enabled, directory, model=None, method="rembg",
                  mask_device="auto", rvm_downsample_ratio=None):
    if not enabled:
        if directory is not None:
            raise ValueError("--mask-dir requires --mask true")
        return None, {"enabled": False}

    from PIL import Image

    if directory is not None:
        if method == "rvm":
            raise ValueError("--mask-dir cannot be combined with --mask-method rvm")
        directory = directory.resolve()
        if not directory.is_dir():
            raise ValueError("Mask directory does not exist: " + str(directory))

        def existing_mask(image, source_frame, camera):
            path = directory / str(source_frame) / f"{camera}.png"
            with Image.open(path) as mask:
                alpha = mask.convert("L")
            if alpha.size != image.size:
                raise ValueError("Mask/image dimensions differ: " + str(path))
            return alpha

        return existing_mask, {"enabled": True, "provider": "existing_masks", "directory": str(directory)}

    model_path = resolve_mask_model(method, model)
    print(f"Mask model ({method}): {model_path}", flush=True)
    digest = hashlib.sha256()
    with model_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    if method == "rvm":
        masker = RvmMasker(model_path, mask_device, rvm_downsample_ratio)
        metadata = masker.policy.metadata
        metadata.update({
            "enabled": True, "provider": "rvm", "checkpoint": str(masker.checkpoint),
            "checkpoint_sha256": digest.hexdigest(),
            "downsample_ratio": rvm_downsample_ratio, "automatic_coarse_max_edge": 512,
            "composite": "original_rgb_with_predicted_alpha", "state_reset": "per_camera"
        })
        return masker, metadata

    # Importing torch first loads its compatible CUDA/cuDNN libraries on Windows.
    policy = MaskDevicePolicy(mask_device)
    try:
        ort = importlib.import_module("onnxruntime")
        rembg = importlib.import_module("rembg")
        sessions = importlib.import_module("rembg.sessions")
    except ImportError as error:
        raise RuntimeError(
            'Automatic masking requires rembg and ONNX Runtime (rembg[gpu] or rembg[cpu]); '
            "or provide --mask-dir. No mask dependency is needed for --mask false."
        ) from error
    model = model_path.stem
    session_type = next((kind for kind in sessions.sessions_class if kind.name() == model), None)
    if session_type is None:
        raise ValueError("No rembg session class found for model: " + model)

    # Preserve each architecture's preprocessing while loading the exact local file.
    class LocalSession(session_type):
        @classmethod
        def download_models(cls, *args, **kwargs):
            return str(model_path)

    metadata = policy.metadata

    def build_session():
        options = ort.SessionOptions()
        if policy.device.type == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDAExecutionProvider is unavailable in ONNX Runtime")
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            providers = [("CUDAExecutionProvider", {"device_id": policy.device.index})]
        else:
            providers = ["CPUExecutionProvider"]
        print(f"Loading rembg model {model_path} on {policy.device}.", flush=True)
        result = LocalSession(model, options, providers=providers)
        result.inner_session.disable_fallback()
        active = result.inner_session.get_providers()
        expected = "CUDAExecutionProvider" if policy.device.type == "cuda" else "CPUExecutionProvider"
        if not active or active[0] != expected:
            raise RuntimeError("Requested execution provider was not activated: " + expected)
        metadata["execution_providers"] = active
        return result

    session = policy.run(build_session)
    session_device = policy.device

    def automatic_mask(image, source_frame, camera):
        def infer():
            nonlocal session, session_device
            if session_device != policy.device:
                session = build_session()
                session_device = policy.device
            return rembg.remove(image, session=session, only_mask=True)

        mask = policy.run(infer)
        if not isinstance(mask, Image.Image) or mask.size != image.size:
            raise RuntimeError("The mask provider returned an invalid image")
        return mask.convert("L")

    metadata.update(enabled=True, provider="rembg", model=model, checkpoint=str(model_path),
                    checkpoint_sha256=digest.hexdigest(), cpu_fallback=True)
    return automatic_mask, metadata


def extract(args):
    from PIL import Image

    source = args.input.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise ValueError("Input directory does not exist: " + str(source))
    if args.start < 0 or args.end <= args.start:
        raise ValueError("Require 0 <= start < end; end is exclusive")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Input/output directories must be separate, not equal or nested")

    # Refuse mixed runs while allowing unrelated calibration/preparation files to coexist.
    frames = list(range(args.start, args.end))
    output_ids = frames if args.keep_frame_ids else list(range(len(frames)))
    destinations = [output / str(frame) for frame in output_ids]
    manifest_path = output / "frame_manifest.json"
    existing_frames = output.is_dir() and any(path.is_dir() and path.name.isdecimal() for path in output.iterdir())
    if manifest_path.exists() or existing_frames or any(path.exists() for path in destinations):
        raise FileExistsError("Output already contains this extraction or a requested frame directory; choose a fresh output")
    all_paths = discover_videos(source, args.extensions)
    excluded = set(args.exclude_camera_indices)
    if any(index < 1 or index > len(all_paths) for index in excluded):
        raise ValueError(f"Camera indices must be in [1, {len(all_paths)}] for the sorted input video list")
    camera_mapping = [dict(index=index, video_name=path.name, path=str(path), image_name=path.stem + ".png",
                           excluded=index in excluded) for index, path in enumerate(all_paths, start=1)]
    for camera in camera_mapping:
        if camera["excluded"]:
            print(f"Excluded input camera {camera['index']} = {camera['video_name']}", flush=True)
    paths = [path for index, path in enumerate(all_paths, start=1) if index not in excluded]
    if not paths:
        raise ValueError("At least one video must remain after camera exclusion")
    warnings = []
    videos = inspect_videos(paths, args.end, warnings)

    executable = shutil.which(args.ffmpeg)
    backend = args.backend
    if backend == "auto":
        backend = "ffmpeg" if executable else "opencv"
    if backend == "ffmpeg" and executable is None:
        raise FileNotFoundError("FFmpeg was not found; set --ffmpeg or use --backend opencv")
    rvm_active = args.mask and args.mask_method == "rvm" and args.mask_dir is None
    if rvm_active and args.rvm_warmup < 0:
        raise ValueError("--rvm-warmup must be nonnegative")
    masker, mask_metadata = create_masker(
        args.mask, args.mask_dir, args.mask_model, args.mask_method,
        args.mask_device, args.rvm_downsample_ratio
    )
    decode_start = max(0, args.start - args.rvm_warmup) if rvm_active else args.start
    if rvm_active:
        mask_metadata["warmup_frames"] = args.start - decode_start

    # Stage all available images before publishing the requested frame directories.
    output.mkdir(parents=True, exist_ok=True)
    video_records = []
    indices = {camera["path"]: camera["index"] for camera in camera_mapping}
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=output) as temporary:
        staging = Path(temporary)
        for frame in output_ids:
            (staging / str(frame)).mkdir()
        for index, video in enumerate(videos):
            print(f"[{index + 1}/{len(videos)}] {video.path.name}: [{decode_start}, {args.end}) via {backend}", flush=True)
            decoded = staging / "_camera"
            decoded.mkdir()
            if backend == "ffmpeg":
                decode_ffmpeg(video, decode_start, args.end, decoded, executable)
            else:
                decode_opencv(video, decode_start, args.end, decoded)
            files = sorted(decoded.glob("*.png"))
            if len(files) > args.end - decode_start:
                raise RuntimeError(f"{video.path.name}: decoder returned too many frames")
            available_end = max(args.start, decode_start + len(files))
            missing_range = [available_end, args.end] if available_end < args.end else None
            if missing_range:
                message = (f"{video.path.name}: missing source frames [{available_end}, {args.end}); "
                           "treated as tail loss, leaving these camera images absent")
                logging.warning(message)
                warnings.append(message)
            video_records.append(dict(asdict(video), path=str(video.path), image_name=video.path.stem + ".png",
                                      camera_index=indices[str(video.path)], extracted_frame_count=available_end - args.start,
                                      extracted_source_start=args.start, extracted_source_end_exclusive=available_end,
                                      missing_source_range=missing_range))

            for ordinal, source_frame in enumerate(range(decode_start, decode_start + len(files))):
                path = decoded / f"{ordinal:09d}.png"
                output_frame = source_frame if args.keep_frame_ids else source_frame - args.start
                target = staging / str(output_frame) / f"{video.path.stem}.png" if source_frame >= args.start else None
                with Image.open(path) as image:
                    if image.size != (video.width, video.height):
                        raise ValueError("Decoded dimensions differ from metadata; check video rotation/size: " + video.path.name)
                    if masker is not None:
                        rgb = image.convert("RGB")
                        alpha = masker(rgb, source_frame, video.path.stem)
                        if target is not None:
                            Image.composite(rgb, Image.new("RGB", rgb.size, "white"), alpha).save(target, compress_level=3)
                    elif image.mode != "RGB":
                        image.convert("RGB").save(target, compress_level=3)
                if target is not None and not target.exists():
                    path.replace(target)
                else:
                    path.unlink()
            decoded.rmdir()

        manifest = {
            "version": 1, "source_path": str(source), "output_path": str(output), "backend": backend,
            "start": args.start, "end_exclusive": args.end, "frame_count": len(frames),
            "output_frame_st": output_ids[0], "output_frame_ed": output_ids[-1] + 1,
            "fps": videos[0].fps, "fps_reference_video": videos[0].path.name, "mask": mask_metadata,
            "warnings": warnings, "synchronization_policy": "frame_index_assume_tail_loss_manual_review",
            "camera_mapping": camera_mapping,
            "frame_mapping": [{"output": out, "source": src} for src, out in zip(frames, output_ids)],
            "videos": video_records,
            "extracted_image_count": sum(record["extracted_frame_count"] for record in video_records),
            "all_requested_images_present": all(record["missing_source_range"] is None for record in video_records),
            "calibration_prepared": False,
            "notes": "Frame-index alignment assumes tail loss. Review warnings and missing camera images before training."
        }
        (staging / "frame_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # Publish the manifest last, including any expected missing tail images.
        for destination in destinations + [manifest_path]:
            if destination.exists():
                raise FileExistsError("Output changed during extraction: " + str(destination))
        for frame in output_ids:
            (staging / str(frame)).rename(output / str(frame))
        (staging / "frame_manifest.json").rename(manifest_path)
    return manifest


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        manifest = extract(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print("Extraction failed: " + str(error), file=sys.stderr)
        return 1
    print(f"Saved {manifest['extracted_image_count']} images in {manifest['frame_count']} requested frame directories "
          f"from {len(manifest['videos'])} selected cameras to {manifest['output_path']}")
    print("Frame mapping and FPS: " + str(Path(manifest["output_path"]) / "frame_manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
