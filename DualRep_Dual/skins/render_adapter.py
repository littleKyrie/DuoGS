# Expose evaluated skin tensors through the existing DuoGS renderer interface.

from DualRep_Dual.utils.geometry import packed_covariance


class GaussianView:
    """Differentiable snapshot implementing the existing DuoGS renderer interface."""

    def __init__(self, spatial, opacity, features, sh_degree):
        self.spatial, self.opacity, self.features = spatial, opacity, features

        # Keep tensor references so rendering gradients reach the skin parameters.
        self.max_sh_degree = round(features.shape[1]**0.5)-1
        self.active_sh_degree = min(sh_degree, self.max_sh_degree)

    @property
    def get_xyz(self):
        return self.spatial.xyz

    @property
    def get_rotation(self):
        return self.spatial.rotations

    @property
    def get_scaling(self):
        return self.spatial.scales

    @property
    def get_opacity(self):
        return self.opacity

    @property
    def get_features(self):
        return self.features

    @property
    def get_features_dc(self):
        return self.features[:, :1]

    @property
    def get_features_rest(self):
        return self.features[:, 1:]

    def get_covariance(self, scaling_modifier=1.0):
        return packed_covariance(self.get_scaling, self.get_rotation, scaling_modifier)
