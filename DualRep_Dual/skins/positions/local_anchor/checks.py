import math
import tempfile
import unittest

import torch

from DualRep_Dual.tests.support import archive, explicit_seeds, joint_frame, tiny_config
from DualRep_Dual.skins.positions.factory import create_position
from DualRep_Dual.utils.geometry import quaternion_matrix


class LocalAnchorChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = tiny_config()

    def strategy(self, sequence, seeds):
        return create_position("local_anchor", sequence, self.config.skins, self.config.memory, seeds=seeds)

    def test_reference_identity_translation_and_order_independence(self):
        sequence = archive(self.tmp.name)
        seeds = explicit_seeds([[0.2, 0.1, 0], [0.4, 0.2, 0]])
        model = self.strategy(sequence, seeds)
        torch.testing.assert_close(model.evaluate(0).xyz, seeds.xyz)
        expected = seeds.xyz + torch.tensor([0.2, 0, 0])
        first = model.evaluate(2).xyz.detach().clone()
        torch.testing.assert_close(first, expected)
        model.evaluate(0)
        torch.testing.assert_close(model.evaluate(2).xyz, first)
        self.assertLessEqual(len(sequence.cache), 2)
        self.assertLessEqual(len(model.mapping.cache), 1)

    def test_rigid_rotation_and_valid_orientation(self):
        xyz = torch.tensor([[0., 0, 0], [1., 0, 0], [0., 1, 0]])
        q = torch.tensor([[math.sqrt(.5), 0, 0, math.sqrt(.5)]]).repeat(3, 1)
        rotation = quaternion_matrix(q)[0]
        sequence = archive(self.tmp.name, {0: joint_frame(xyz), 2: joint_frame(xyz@rotation.T, q)})
        seeds = explicit_seeds([[.2, .3, .1]])
        state = self.strategy(sequence, seeds).evaluate(2)
        torch.testing.assert_close(state.xyz, seeds.xyz@rotation.T, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(quaternion_matrix(state.rotations)[0], rotation, atol=1e-6, rtol=1e-6)

    def test_dynamic_neighbors_with_fixed_owner_and_fixed_mode_control(self):
        first = [[0., 0, 0], [.3, 0, 0], [.9, 0, 0], [0, 1.2, 0]]
        second = [[0., 0, 0], [.8, 0, 0], [.1, 0, 0], [0, 1.2, 0]]
        sequence = archive(self.tmp.name, {0: joint_frame(first), 1: joint_frame(second)})
        seeds = explicit_seeds([[0., 0, 0]])
        model = self.strategy(sequence, seeds)
        self.assertEqual(model.mapping.get(0).indices[0].tolist(), [0, 1])
        self.assertEqual(model.mapping.get(1).indices[0].tolist(), [0, 2])
        self.assertEqual(seeds.context["owners"].item(), 0)
        self.config.skins.position["neighbor_mode"] = "fixed"
        control = self.strategy(sequence, seeds)
        self.assertEqual(control.mapping.get(1).indices[0].tolist(), [0, 1])

    def test_finite_gradients_and_hard_geometric_bounds(self):
        sequence = archive(self.tmp.name)
        seeds = explicit_seeds([[.2, .1, 0], [.3, .2, 0]])
        model = self.strategy(sequence, seeds)
        state = model.evaluate(1)
        loss = state.xyz.sum()+state.rotations[..., 1:].sum()+state.scales.sum()
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        for gradient in grads:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        with torch.no_grad():
            model.offset.fill_(100)
            model.rotation.fill_(100)
            model.scale.fill_(100)
        state = model.evaluate(2)
        self.assertTrue(((state.xyz-state.baseline_xyz).norm(dim=-1) <= model.radius[:, 0]+1e-6).all())
        self.assertTrue((state.scales/model.base_log_scales.exp() <= math.exp(model.config.max_log_scale)+1e-5).all())
        torch.testing.assert_close(state.rotations.norm(dim=-1), torch.ones(2))
        for f in sequence.frames:
            self.assertFalse(sequence.frame(f).xyz.requires_grad)
        sequence.verify_integrity()

    def test_single_joint_and_extreme_distances(self):
        sequence = archive(self.tmp.name, {0: joint_frame([[0., 0, 0]]), 2: joint_frame([[5., 0, 0]])})
        seeds = explicit_seeds([[100., 0, 0]])
        model = self.strategy(sequence, seeds)
        model.config.weight_radius = 0.01
        mapping = model.mapping.get(2)
        torch.testing.assert_close(mapping.weights.sum(-1), torch.ones(1))
        torch.testing.assert_close(model.evaluate(2).xyz, torch.tensor([[105., 0, 0]]))
