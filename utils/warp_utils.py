import numpy as np
import torch
import sys 
from torch import nn
from sklearn.neighbors import NearestNeighbors

from rich.console import Console
from utils.calc_utils import *
from utils.general_utils import read_ply_and_export_matrix
import os
import copy
CONSOLE = Console(width=120)

class Warpper():

    # Python can add new attributes to the class at runtime by other member methods. 
    # In this class, record_gaussian() will add raw_xyz and raw_rot attributes to the class.
    def __init__(self, stFrame= 1, edFrame = 2, step = 1):
        self.xyz_velocity = torch.empty(0).cuda()
        self.stFrame_ = stFrame
        self.edFrame_ = edFrame
        self.step_ = step

    def compute_next_frame(self, frame_idx):
        next_frame_idx = frame_idx + self.step_
        return next_frame_idx
    
    def compute_last_frame(self, frame_idx):
        next_frame_idx = frame_idx - self.step_
        return next_frame_idx

    # Compute the relative transformation between the source and destination point clouds from corresponding frame joints.
    def loadMotion(self, motionFolder, frame_idx, sequential = False, start_frame = 0):
        # Get the index of the last frame as start frame
        last_idx = self.compute_last_frame(frame_idx)
        start_frame = last_idx if (sequential and last_idx > start_frame) else start_frame

        # Load joint GS of start frame as source point cloud
        src = os.path.join(motionFolder, 'ckt', f'point_cloud_{start_frame}.ply')
        self.src_gs = torch.from_numpy(read_ply_and_export_matrix(src)).cuda().to(torch.float32)
        self.current_xyz = self.src_gs[:, :3] # extract and save position param of each original src_GS

        # Load joint GS of current frame as destination point cloud
        dst = os.path.join(motionFolder, 'ckt', f'point_cloud_{frame_idx}.ply')
        self.dst_gs = torch.from_numpy(read_ply_and_export_matrix(dst)).cuda().to(torch.float32)
        self.next_xyz = self.dst_gs[:, :3] # extract and save position param of each original dst_GS

        self.current_number = self.src_gs.shape[0]
        self.next_number = self.dst_gs.shape[0]
        self.gaussian_number = min(self.src_gs.shape[0], self.dst_gs.shape[0])

        # Preserve only the first gaussian_number of src_gs and dst_gs 
        self.src_gs = self.src_gs[:self.gaussian_number]
        self.dst_gs = self.dst_gs[:self.gaussian_number]

        # Extract positions from src_gs as real joint positions
        self.joint = self.src_gs[:, :3]

        # Compute the relative transformation between src_gs and dst_gs as the relative transformation between the complete dynamic scene of neighboring frames.
        # Rotaion
        rel_rotations = quaternion_multiply(norm_quaternion(self.dst_gs[:, -4:]), quaternion_inverse(self.src_gs[:, -4:]))
        rel_rotations = norm_quaternion(rel_rotations)
        rel_rots = build_rotation(rel_rotations) # (N, 3, 3)

        # Translation
        src_xyz = self.src_gs[:, :3].reshape(-1, 3, 1) # (N, 3) -> (N, 3, 1), make position a column vector for matrix multiplication
        dst_xyz = self.dst_gs[:, :3].reshape(-1, 3, 1) # -1 means aoto inference this dimension based on the other dimensions and the total number of elements in the tensor. 
        rel_xyz = dst_xyz - torch.einsum("ijk,ikn->ijn", rel_rots, src_xyz)

        rel_trans = torch.cat([rel_rots, rel_xyz], dim=2)
        self.rel_trans = rel_trans.reshape(-1, 3, 4)
        self.rel_trans = nn.Parameter(self.rel_trans, requires_grad=True)

    # Compute and save the skin-to-joint interpolation weights and indices using KNN search
    def skin2JointInterpolation(self, points, k=8, l = 0.02):
        points_np = points.detach().cpu().numpy() # Use cpu() to move the tensor from GPU to CPU and create a new Tensor object.
        joints_np = self.joint.detach().cpu().numpy()
        nbrs = NearestNeighbors(n_neighbors=k, algorithm='kd_tree').fit(joints_np) # Use fit(joints) to make joints as the reference points for nearest neighbor search. 
        dists, indices = nbrs.kneighbors(points_np) # Use kneighbors(points) to find the k nearest neighbors of each point in points from fitted joints.
        self.dist_ = torch.from_numpy(dists[:, ]).float().to(points.device) # (N_points, k), k is cause fitted joints are the reference points and points are the query points.
        self.indices_ = torch.from_numpy(indices[:, ]).long().to(points.device) # Convert to Tensor
        self.graph_weights_ = torch.exp(-1 * self.dist_ ** 2 / l ** 2)
        self.graph_weights_ = self.graph_weights_ / self.graph_weights_.sum(dim=1, keepdim=True)
        self.graph_weights_ = self.graph_weights_.unsqueeze(-1).detach() # This detach make the graph_weights_ not require gradient, which is important for the training of the model.
        return self.graph_weights_, self.indices_ # unsqueeze(dim) will add a new dimension with size 1 to the tensor at the specified dim, which is useful for broadcasting(make dimension match in Tensor operations).

    def record_gaussian(self, gaussians):
        # Use copy.deepcopy to create a new instance of input gaussians(only skins in current code) and store it as canonical_gaussians.
        self.canonical_gaussians = copy.deepcopy(gaussians)
        # Set requires_grad to False for the attributes of canonical_gaussians to prevent them from being updated during training.
        self.canonical_gaussians._xyz.requires_grad = False
        self.canonical_gaussians._features_dc.requires_grad = False
        self.canonical_gaussians._features_rest.requires_grad = False
        self.canonical_gaussians._scaling.requires_grad = False
        self.canonical_gaussians._rotation.requires_grad = False
        self.canonical_gaussians._opacity.requires_grad = False

        # Store the raw_xyz and raw_rot attributes of the input gaussians object as attributes of the Warpper class.
        self.raw_xyz = gaussians.get_xyz.clone().detach().requires_grad_(False)
        self.raw_rot = gaussians.get_rotation.clone().detach().requires_grad_(False)

    def save_motion(self, frame_idx, path):
        os.makedirs(path, exist_ok = True)
        rel_trans_np = self.rel_trans.detach().cpu().numpy()
        np.savez_compressed(os.path.join(path, f'joint_RT_{frame_idx}.npz'), rel_trans_np)

    # Initialize the skins using the relative transformation and the skin-to-joint interpolation weights and indices.
    def warping(self, gaussians, raw_xyz, raw_rot):
        RT = self.rel_trans
        R = RT[..., :3] # (N_joints, 3, 4) -> (N_joints, 3, 3)
        RT_gathered = RT[self.indices_] # (N_skins, k, 3, 4), use each element in indices_ as an index to gether a 3*4 matrix element from the RT Tensor.
        # Get relative rotation and translation of each joint for the corresponding skin point
        rotations = RT_gathered[..., :3] 
        translations = RT_gathered[..., 3] 

        # Update the position of each skin point using the relative transformation of its k nearest joints.
        pos = raw_xyz.detach()
        pos_expanded = pos.unsqueeze(1).expand(-1, self.indices_.size(1), -1) # (N_skins, 3) -> (N_skins, 1, 3) -> (N_skins, k, 3).
        pos_transformed = torch.einsum('gkij,gkj->gki', rotations, pos_expanded) + translations # (N_skins, k, 3)
        pos_out = torch.sum(pos_transformed * self.graph_weights_, dim=1) # (N_skins, 3)
        
        # Mix the rotation of the skin and the rotation of the joint to get the initial rotation of the skin in the next frame.
        R_out = torch.einsum('gkij,gk->gij', rotations, self.graph_weights_.squeeze(-1)) # (N_skins, 3, 3)
        rots = norm_quaternion(raw_rot.detach())
        R = batch_qvec2rotmat_torch(rots)
        result = torch.matmul(R_out, R) 
        new_rots = batch_rotmat2qvec_torch(result)

        # Save the initial position and rotation of the skin points of current frame
        gaussians._xyz = pos_out
        gaussians._rotation = new_rots


