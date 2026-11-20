# Read frozen CPU trajectory shards with bounded caching and a reference graph.

import json
from pathlib import Path

import numpy as np
import torch

from DualRep_Dual.core.types import JointFrame
from DualRep_Dual.utils.io import file_hash
from DualRep_Dual.utils.memory import BoundedCache


class FrozenJointTrajectory:
    """Immutable CPU frame shards, fetched in arbitrary order through a bounded cache."""

    def __init__(self, directory, cache_frames=2):
        self.directory = Path(directory).resolve()
        self.index_path = self.directory / "index.json"
        self.index_hash = file_hash(self.index_path)
        self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        if self.index.get("format") != "DualRep_Dual-joints" or self.index.get("version") != 1:
            raise ValueError("Unsupported joint archive schema")
        self.records = {int(r["frame"]): r for r in self.index["frames"]}
        self.frames = list(self.records)
        if not self.frames or self.frames != sorted(set(self.frames)) or len(self.records) != len(self.index["frames"]):
            raise ValueError("Joint archive frames must be unique and increasing")
        self.fps = float(self.index["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Invalid archive fps")

        # Cache only a few CPU frames and build the graph lazily.
        self.cache = BoundedCache(cache_frames)
        self._graph = None
        self._spacing = None

        # Validate index times and paths before checking the first frame tensors.
        for f in self.frames:
            record = self.records[f]
            if not np.isclose(record["time"], (f - self.frames[0]) / self.fps):
                raise ValueError("Inconsistent frame times")
            path = (self.directory / record["file"]).resolve()
            if self.directory not in path.parents or not path.is_file():
                raise ValueError("Invalid or missing joint shard")
        self.frame(self.frames[0])

    @property
    def count(self):
        return int(self.index["joint_count"])

    @property
    def max_time(self):
        return self.time(self.frames[-1])

    def time(self, frame):
        if frame not in self.records:
            raise KeyError("Unobserved frame: " + str(frame))
        return float(self.records[frame]["time"])

    def frame(self, frame):
        if frame not in self.records:
            raise KeyError("Unobserved frame: " + str(frame))
        cached = self.cache.get(frame)
        if cached is not None:
            return cached

        # On cache misses, verify shard contents and persistent joint IDs.
        record = self.records[frame]
        path = self.directory / record["file"]
        if file_hash(path) != record["sha256"]:
            raise ValueError("Joint shard checksum mismatch: " + str(frame))
        value = JointFrame(**torch.load(
            path, map_location="cpu", weights_only=True
        )).validate()
        if len(value.xyz) != self.count or not torch.equal(value.ids, torch.arange(self.count)):
            raise ValueError("Joint identity contract violated")
        return self.cache.put(frame, value)

    def verify_integrity(self):
        if file_hash(self.index_path) != self.index_hash:
            raise ValueError("Joint index changed after loading")
        for record in self.records.values():
            if file_hash(self.directory / record["file"]) != record["sha256"]:
                raise ValueError("Frozen joint archive changed")

    def graph(self):
        if self._graph is None:
            from scipy.spatial import cKDTree
            xyz = self.frame(self.frames[0]).xyz.numpy()

            # Build spatial neighbors from the first archived frame and retain their IDs.
            k = min(int(self.index["graph_k"]), self.count - 1)
            if k == 0:
                self._graph = np.empty((self.count, 0), dtype=np.int64)
                self._spacing = np.ones(self.count, dtype=np.float32) * 0.01
            else:
                distances, ids = cKDTree(xyz).query(xyz, k=k + 1)
                # Explicitly exclude self even for duplicate positions.
                rows, scales = [], []
                for owner in range(self.count):
                    keep = ids[owner] != owner
                    rows.append(ids[owner][keep][:k])
                    scales.append(max(float(np.median(distances[owner][keep][:k])), 1e-5))
                self._graph = np.asarray(rows, dtype=np.int64)
                self._spacing = np.asarray(scales, dtype=np.float32)
        return self._graph, self._spacing


def load_joint_trajectory(joints_archive, cache_frames=2):
    """Open a frozen trajectory; callers explicitly verify the complete archive."""
    return FrozenJointTrajectory(joints_archive, cache_frames)
