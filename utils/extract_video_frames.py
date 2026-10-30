"""Extract synchronized multi-view videos into frame-directory RGB datasets."""
import argparse
from dataclasses import asdict, dataclass
import importlib
import json
import math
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
    result.add_argument("--backend", choices=("auto", "ffmpeg", "opencv"), default="auto")
    result.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable name or full path")
    result.add_argument("--extensions", nargs="+", default=[".mp4"], help="Video suffixes, e.g. .mp4 .mov .avi")
    result.add_argument("--keep-frame-ids", action="store_true", help="Keep source frame numbers instead of starting at zero")
    result.add_argument("--mask-dir", type=Path,
                        help="Existing grayscale masks: <directory>/<SOURCE_FRAME>/<CAMERA>.png; white is foreground")
    result.add_argument("--mask-model", default="u2net_human_seg",
                        choices=("u2net_human_seg", "u2net", "u2netp", "isnet-general-use", "birefnet-general"),
                        help="Optional local rembg model, used without --mask-dir")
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


def inspect_videos(paths, end):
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
                raise ValueError(f"{path.name}: end={end} exceeds reported frame count {frame_count}")
            videos.append(VideoInfo(path, float(fps), int(width), int(height), frame_count))
        finally:
            capture.release()

    # Extraction does not invent synchronization or silently resample cameras.
    if any(not math.isclose(video.fps, videos[0].fps, abs_tol=0.001, rel_tol=0) for video in videos):
        raise ValueError("Camera FPS values differ; synchronize/resample videos before extraction")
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
                    raise RuntimeError(f"{video.path.name}: video ended before source frame {frame}")
                continue
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"{video.path.name}: failed to decode source frame {frame}")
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


def create_masker(enabled, directory, model):
    if not enabled:
        if directory is not None:
            raise ValueError("--mask-dir requires --mask true")
        return None, {"enabled": False}

    from PIL import Image

    if directory is not None:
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

    # Optional CPU inference stays separate from torch/CUDA training dependencies.
    try:
        rembg = importlib.import_module("rembg")
    except ImportError as error:
        raise RuntimeError(
            'Automatic masking requires rembg: uv pip install --python .venv -c requirements.txt "rembg[cpu]"; '
            "or provide --mask-dir. No mask dependency is needed for --mask false."
        ) from error
    print(f"Loading optional rembg model {model}; first use may download model weights.", flush=True)
    session = rembg.new_session(model, providers=["CPUExecutionProvider"])

    def automatic_mask(image, source_frame, camera):
        mask = rembg.remove(image, session=session, only_mask=True)
        if not isinstance(mask, Image.Image) or mask.size != image.size:
            raise RuntimeError("The mask provider returned an invalid image")
        return mask.convert("L")

    return automatic_mask, {"enabled": True, "provider": "rembg", "model": model, "device": "cpu"}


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
    paths = discover_videos(source, args.extensions)
    videos = inspect_videos(paths, args.end)

    executable = shutil.which(args.ffmpeg)
    backend = args.backend
    if backend == "auto":
        backend = "ffmpeg" if executable else "opencv"
    if backend == "ffmpeg" and executable is None:
        raise FileNotFoundError("FFmpeg was not found; set --ffmpeg or use --backend opencv")
    masker, mask_metadata = create_masker(args.mask, args.mask_dir, args.mask_model)

    # Stage all cameras before publishing a complete multi-view frame set.
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=output) as temporary:
        staging = Path(temporary)
        for frame in output_ids:
            (staging / str(frame)).mkdir()
        for index, video in enumerate(videos):
            print(f"[{index + 1}/{len(videos)}] {video.path.name}: [{args.start}, {args.end}) via {backend}", flush=True)
            decoded = staging / "_camera"
            decoded.mkdir()
            if backend == "ffmpeg":
                decode_ffmpeg(video, args.start, args.end, decoded, executable)
            else:
                decode_opencv(video, args.start, args.end, decoded)
            files = sorted(decoded.glob("*.png"))
            if len(files) != len(frames):
                raise RuntimeError(f"{video.path.name}: expected {len(frames)} decoded frames, received {len(files)}")

            for ordinal, (source_frame, output_frame) in enumerate(zip(frames, output_ids)):
                path = decoded / f"{ordinal:09d}.png"
                target = staging / str(output_frame) / f"{video.path.stem}.png"
                with Image.open(path) as image:
                    if image.size != (video.width, video.height):
                        raise ValueError("Decoded dimensions differ from metadata; check video rotation/size: " + video.path.name)
                    if masker is not None:
                        rgb = image.convert("RGB")
                        alpha = masker(rgb, source_frame, video.path.stem)
                        Image.composite(rgb, Image.new("RGB", rgb.size, "white"), alpha).save(target, compress_level=3)
                    elif image.mode != "RGB":
                        image.convert("RGB").save(target, compress_level=3)
                if not target.exists():
                    path.replace(target)
                else:
                    path.unlink()
            decoded.rmdir()

        manifest = {
            "version": 1, "source_path": str(source), "output_path": str(output), "backend": backend,
            "start": args.start, "end_exclusive": args.end, "frame_count": len(frames),
            "output_frame_st": output_ids[0], "output_frame_ed": output_ids[-1] + 1,
            "fps": videos[0].fps, "mask": mask_metadata,
            "frame_mapping": [{"output": out, "source": src} for src, out in zip(frames, output_ids)],
            "videos": [dict(asdict(video), path=str(video.path), image_name=video.path.stem + ".png") for video in videos],
            "calibration_prepared": False,
            "notes": "Images only. Prepare undistorted/centered calibration and initial PLY separately. Synchronization is assumed."
        }
        (staging / "frame_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # Publish the manifest last; its presence marks a fully decoded extraction.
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
    print(f"Saved {manifest['frame_count']} frames x {len(manifest['videos'])} cameras to {manifest['output_path']}")
    print("Frame mapping and FPS: " + str(Path(manifest["output_path"]) / "frame_manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
