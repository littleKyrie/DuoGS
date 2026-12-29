"""Provision only the RoMa inference modules and verified indoor weights."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

from DualRep_Dual.utils.io import file_hash


PACKAGES = [
    "romatch @ git+https://github.com/Parskatt/RoMa.git@a1494f87ab85485ad8a92a981876ca837e2334e4",
    "einops==0.8.1", "kornia==0.8.2", "kornia-rs==0.1.10", "loguru==0.7.3",
    "win32-setctime==1.2.0; sys_platform == 'win32'",
]
WEIGHTS = {
    "roma_indoor.pth": (
        "https://github.com/Parskatt/storage/releases/download/roma/roma_indoor.pth",
        "4d3dca889ae1ef245123dc62aab914475c7bbf41f2c8002606450fb6cf2d91e6"),
    "dinov2_vitl14_pretrain.pth": (
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
        "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"),
}


def ensure_weight(path, url, expected):
    if path.exists():
        if file_hash(path) != expected:
            raise ValueError(f"Unexpected RoMa weight SHA256, file preserved: {path}")
        return
    print("Downloading", url, flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        with urlopen(url, timeout=120) as response, candidate.open("xb") as dst:
            shutil.copyfileobj(response, dst)
        if file_hash(candidate) != expected:
            raise ValueError(f"Downloaded weight failed SHA256: {path.name}")
        candidate.rename(path)


def provision(directory):
    directory.mkdir(parents=True, exist_ok=True)
    modules = directory / ("roma-inference-a1494f8-" + sys.implementation.cache_tag)
    if not modules.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            target = Path(tmp) / "modules"
            subprocess.run(["uv", "pip", "install", "--cache-dir", str(Path(tmp)/"uv-cache"),
                            "--python", sys.executable,
                            "--target", str(target), "--no-deps", *PACKAGES], check=True)
            subprocess.run([sys.executable, "-I", "-B", "-c",
                            "import sys; sys.path.insert(0,sys.argv[1]); import torch,romatch; assert romatch.roma_indoor",
                            str(target)], check=True)
            target.rename(modules)
    for name, (url, expected) in WEIGHTS.items():
        ensure_weight(directory / name, url, expected)
    return modules
