# Evaluate frozen per-frame neighbors, weights, and transforms from reference pools.

from dataclasses import dataclass

import numpy as np
import torch

from DualRep_Dual.utils.geometry import matrix_quaternion, project_rotations, quaternion_matrix
from DualRep_Dual.utils.memory import BoundedCache


@dataclass
class FrameMapping:
    indices: torch.Tensor
    weights: torch.Tensor
    baseline: torch.Tensor
    offset_transform: torch.Tensor
    rotations: torch.Tensor
    owner_rotations: torch.Tensor
    fallback: torch.Tensor


class LocalMapping:
    def __init__(self, sequence, seeds, config, memory):
        self.sequence, self.seeds, self.config = sequence, seeds, config
        self.cache = BoundedCache(memory.mapping_cache_frames)
        self.chunk = memory.query_chunk
        graph, _ = sequence.graph()
        origin = sequence.frame(sequence.frames[0]).xyz.numpy()
        self.pools = {}

        # Skins with the same owner share a fixed pool expanded on the reference graph.
        for owner in torch.unique(seeds.context["owners"]).tolist():
            if owner == -1:
                continue
            pool, frontier = {owner}, {owner}
            for _ in range(config.candidate_hops):
                frontier = set(graph[list(frontier)].reshape(-1).tolist()) - pool if frontier else set()
                pool.update(frontier)
            pool.discard(owner)
            ordered = sorted(pool, key=lambda j: (float(np.linalg.norm(origin[j] - origin[owner])), j))
            self.pools[owner] = [owner] + ordered[:config.candidate_limit - 1]

    @torch.no_grad()
    def get(self, frame):
        self.sequence.time(frame)
        cached = self.cache.get(frame)
        if cached is not None:
            return cached

        # Allocate only the requested frame outputs on the CPU.
        seeds, cfg = self.seeds, self.config
        n, k = len(seeds.xyz), min(cfg.k, self.sequence.count)
        ids_out = np.empty((n, k), np.int64)
        weights_out = np.zeros((n, k), np.float32)
        base = np.empty((n, 3), np.float32)
        offset = np.empty((n, 3, 3), np.float32)
        rots = np.empty((n, 3, 3), np.float32)
        owner_rots = np.empty((n, 3, 3), np.float32)
        fallback_out = np.zeros(n, bool)
        current = self.sequence.frame(frame)
        pf, rf = current.xyz.numpy(), quaternion_matrix(current.rotations).numpy()
        seed_rotations = quaternion_matrix(seeds.rotations).numpy()

        # Group seeds by reference frame and process candidate queries in chunks.
        for reference in torch.unique(seeds.context["ref_frames"]).tolist():
            if reference == -1:
                # Static Skins have no owner, neighbors, or joint-relative motion.
                rows = (seeds.context["ref_frames"] == -1).numpy()
                ids_out[rows] = -1
                base[rows] = seeds.xyz[rows].numpy()
                offset[rows] = owner_rots[rows] = np.eye(3)
                rots[rows] = seed_rotations[rows]
                continue
            ref = self.sequence.frame(reference)
            pr, rr = ref.xyz.numpy(), quaternion_matrix(ref.rotations).numpy()
            members = (seeds.context["ref_frames"] == reference).nonzero().flatten().numpy()
            for start in range(0, len(members), self.chunk):
                row = members[start:start + self.chunk]
                owners = seeds.context["owners"][row].numpy()
                x0, spacing = seeds.xyz[row].numpy(), seeds.spacing[row].numpy()
                pools = [self.pools[int(owner)] for owner in owners]
                width = max(len(pool) for pool in pools)
                candidates = np.asarray(
                    [pool + [pool[0]] * (width - len(pool)) for pool in pools],
                    dtype=np.int64
                )
                valid_slots = np.arange(width)[None] < np.asarray([len(pool) for pool in pools])[:, None]

                # Transport each seed with every candidate; use the owner prediction as the query.
                rel = rf[candidates] @ rr[candidates].transpose(0, 1, 3, 2)
                transported = pf[candidates] + np.einsum(
                    "ncij,ncj->nci", rel, x0[:, None] - pr[candidates]
                )
                query = transported[:, 0]
                distances = np.linalg.norm(pf[candidates] - query[:, None], axis=-1)
                motion_drift = np.linalg.norm(transported - query[:, None], axis=-1)

                # Filter by spatial support and motion consistency, always retaining the owner.
                valid = valid_slots & (
                    distances <= cfg.support_radius * spacing
                ) & (
                    motion_drift <= cfg.max_blend_drift * spacing
                )
                valid[:, 0] = True

                # A ranks current-frame candidates; A0 retains reference-frame neighbor IDs.
                select_dist = distances.copy()
                if cfg.neighbor_mode == "fixed":
                    select_dist = np.linalg.norm(pr[candidates] - x0[:, None], axis=-1)
                    select_dist[~valid_slots] = np.inf
                else:
                    select_dist[~valid] = np.inf
                select_dist[:, 0] = -np.inf  # Owner is always the first contributor.
                order = np.argsort(select_dist, axis=-1, kind="stable")[:, :min(k, width)]
                if order.shape[1] < k:
                    order = np.pad(order, ((0, 0), (0, k - order.shape[1])), constant_values=0)
                pick = np.arange(len(row))[:, None]
                chosen_ids = candidates[pick, order]
                chosen_dist = distances[pick, order]
                chosen_valid = valid[pick, order]
                # Padding must not duplicate the owner's weight.
                if width < k:
                    chosen_valid[:, width:] = False

                # Normalize valid distance weights and fall back to the owner for excessive drift.
                logits = -(chosen_dist / (cfg.weight_radius * spacing)) ** 2
                logits[~chosen_valid] = -np.inf
                logits -= np.max(logits, axis=1, keepdims=True)
                weights = np.exp(logits)
                weights /= weights.sum(axis=1, keepdims=True)
                chosen_rel = rel[pick, order]
                chosen_positions = transported[pick, order]
                blended = (chosen_positions * weights[..., None]).sum(axis=1)
                fallback = np.linalg.norm(blended - query, axis=-1) > cfg.max_blend_drift * spacing[:, 0]
                weights[fallback] = 0
                weights[fallback, 0] = 1
                blended = (chosen_positions * weights[..., None]).sum(axis=1)

                # Blend offset transforms linearly and project output rotations back to SO(3).
                rotation = (chosen_rel * weights[..., None, None]).sum(axis=1)
                ids_out[row], weights_out[row], base[row] = chosen_ids, weights, blended
                offset[row] = rotation @ rr[owners]
                rots[row] = project_rotations(torch.from_numpy(rotation)).numpy() @ seed_rotations[row]
                owner_rots[row], fallback_out[row] = rf[owners], fallback
        result = FrameMapping(
            torch.from_numpy(ids_out),
            torch.from_numpy(weights_out),
            torch.from_numpy(base),
            torch.from_numpy(offset),
            matrix_quaternion(torch.from_numpy(rots)),
            torch.from_numpy(owner_rots),
            torch.from_numpy(fallback_out)
        )
        return self.cache.put(frame, result)
