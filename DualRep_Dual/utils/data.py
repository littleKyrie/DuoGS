# CPU calibration metadata and single-view image loading on demand.

"""CPU calibration metadata and bounded, single-view image loading."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from DualRep_Dual.utils.io import load_colmap_parser
from DualRep_Dual.utils.memory import BoundedCache


@dataclass
class CameraSpec:
    name: str
    w2c: np.ndarray
    fx: float
    fy: float
    width: int
    height: int


def calibration_format(source, selected="auto"):
    source = Path(source)
    transforms = (source / "transforms.json").is_file()
    colmap = any((source / p / "cameras.bin").is_file() or (source / p / "cameras.txt").is_file()
                 for p in ("sparse/0", "colmap/sparse/0"))

    # Automatic detection requires an unambiguous calibration source.
    if selected == "auto":
        if transforms and colmap:
            raise ValueError("Both transforms.json and COLMAP exist; select data.format explicitly")
        selected = "transforms" if transforms else "colmap" if colmap else None
    if selected is None or (selected == "colmap" and not colmap) or (selected == "transforms" and not transforms):
        raise FileNotFoundError("Prepared camera calibration was not found")
    return selected


def colmap_directory(source):
    for subpath in ("sparse/0", "colmap/sparse/0"):
        path = Path(source) / subpath
        if (path / "cameras.bin").exists() or (path / "cameras.txt").exists():
            return path
    raise FileNotFoundError("COLMAP sparse calibration directory missing")


class StreamingDataset:
    def __init__(self, config, image_cache_views=0):
        self.config = config
        self.source = Path(config.source_path)
        self.format = calibration_format(self.source, config.format)
        # self.cache is a bounded cache for storing recently accessed images, with a maximum size of image_cache_views. 
        self.cache = BoundedCache(image_cache_views)
        # Extract extrinsics and intrinsics from all cameras and save as world-to-camera matrices.
        self.cameras = self._calibration()
        # Validate that all camera extrinsics are finite rigid transforms.
        for camera in self.cameras:
            rotation = camera.w2c[:3, :3]
            if (not np.isfinite(camera.w2c).all() or not np.allclose(camera.w2c[3], [0, 0, 0, 1])
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                    or not np.isclose(np.linalg.det(rotation), 1., atol=1e-4)):
                raise ValueError("Camera extrinsics must contain a finite rigid world-to-camera transform")

        # Use the DuoGS COLMAP holdout split with calibration shared across frames.
        # Split training and evaluation cameras only for COLMAP sources.
        self.train_names, self.eval_names = [], []
        for i, spec in enumerate(self.cameras):
            target = self.eval_names if config.eval and self.format == "colmap" and i % 8 == 0 else self.train_names
            target.append(spec.name)
        if not self.train_names:
            raise ValueError("No training cameras remain after DuoGS holdout split")
        if config.eval and self.format == "transforms":
            raise ValueError("Original transforms reader has no holdout split; use eval=false")
        # Build a name-to-camera mapping for fast lookup and validate uniqueness.
        self.by_name = {c.name: c for c in self.cameras}
        if len(self.by_name) != len(self.cameras):
            raise ValueError("Duplicate image/camera names")

    def _calibration(self):
        specs = []
        if self.format == "colmap":
            parser = load_colmap_parser()
            path = colmap_directory(self.source)
            if (path / "cameras.bin").exists() and (path / "images.bin").exists():
                intrinsics = parser.read_intrinsics_binary(str(path / "cameras.bin"))
                extrinsics = parser.read_extrinsics_binary(str(path / "images.bin"))
            else:
                intrinsics = parser.read_intrinsics_text(str(path / "cameras.txt"))
                extrinsics = parser.read_extrinsics_text(str(path / "images.txt"))

            # Convert supported COLMAP intrinsics and extrinsics to CPU camera records.
            for extr in extrinsics.values():
                intr = intrinsics[extr.camera_id]
                if intr.model == "PINHOLE":
                    fx, fy, cx, cy = intr.params
                elif intr.model == "SIMPLE_PINHOLE":
                    fx, cx, cy = intr.params
                    fy = fx
                else:
                    raise ValueError("Images must be undistorted PINHOLE/SIMPLE_PINHOLE")
                self._check_intrinsics(fx, fy, cx, cy, intr.width, intr.height)
                w2c = np.eye(4, dtype=np.float32)
                w2c[:3, :3], w2c[:3, 3] = parser.qvec2rotmat(extr.qvec), extr.tvec
                specs.append(CameraSpec(Path(extr.name).name, w2c, float(fx), float(fy), intr.width, intr.height))
            return sorted(specs, key=lambda c: Path(c.name).stem)

        # Convert transforms coordinates to the renderer's world-to-camera convention.
        contents = json.loads((self.source / "transforms.json").read_text(encoding="utf-8"))
        for frame in contents["frames"]:
            name = str(frame["file_path"])
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Camera image names must be relative paths inside each frame")
            image = self.source / str(self.config.frames[0]) / name
            with Image.open(image) as im:
                width, height = im.size
            fx, fy = frame["fl_x"], frame["fl_y"]
            self._check_intrinsics(
                fx, fy,
                frame.get("cx", width / 2), frame.get("cy", height / 2),
                width, height
            )
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
            w2c = np.linalg.inv(c2w @ np.diag([1, -1, -1, 1])).astype(np.float32)
            specs.append(CameraSpec(name, w2c, float(fx), float(fy), width, height))
        if not specs:
            raise ValueError("Calibration has no cameras")
        return specs

    @staticmethod
    def _check_intrinsics(fx, fy, cx, cy, width, height):
        if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy, width, height) <= 0:
            raise ValueError("Invalid camera intrinsics")
        if abs(cx - width / 2) > 0.51 or abs(cy - height / 2) > 0.51:
            raise ValueError("Baseline FoV renderer assumes a centered principal point; prepare centered images/intrinsics")

    def validate_images(self):
        for f in self.config.frames:
            for c in self.cameras:
                path = self.source / str(f) / c.name
                with Image.open(path) as image:
                    if image.size != (c.width, c.height):
                        raise ValueError("Image/calibration dimensions differ: " + str(path))

    def image(self, frame, name):
        if frame not in self.config.frames or name not in self.by_name:
            raise KeyError("Unknown frame or camera")

        # Reuse cached CPU images or decode only the requested view.
        key = (frame, name)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        spec = self.by_name[name]
        with Image.open(self.source / str(frame) / name) as image:
            size = (
                max(1, spec.width // self.config.resolution),
                max(1, spec.height // self.config.resolution)
            )
            rgba = np.array(image.convert("RGBA").resize(size, Image.Resampling.LANCZOS), copy=True)

        # Composite resized RGBA against the background and return contiguous CHW RGB.
        array = torch.from_numpy(rgba).float().permute(2, 0, 1) / 255
        rgb = array[:3] * array[3:4] + float(self.config.white_background) * (1 - array[3:4])
        return self.cache.put(key, rgb.contiguous())

    def camera(self, frame, name, device):
        # Delayed import: scene also imports the DuoGS CUDA GaussianModel.
        from scene.cameras import Camera
        import math

        # Construct the Camera for rendering and transfer only the current target image.
        spec, image = self.by_name[name], self.image(frame, name)
        camera = Camera(
            colmap_id=name,
            R=spec.w2c[:3, :3].T,
            T=spec.w2c[:3, 3],
            FoVx=2 * math.atan(spec.width / (2 * spec.fx)),
            FoVy=2 * math.atan(spec.height / (2 * spec.fy)),
            image=image,
            gt_alpha_mask=None,
            image_name=name,
            uid=next(i for i, item in enumerate(self.cameras) if item.name == name),
            data_device="cpu"
        )
        return camera, image.to(device)
