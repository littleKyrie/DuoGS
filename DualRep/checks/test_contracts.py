import contextlib
import io
import json
import math
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from DualRep.checks.support import archive, joint_frame, tiny_config
from DualRep.evaluation.geometry import depth_errors, point_cloud_errors, silhouette_iou
from DualRep.evaluation.trajectories import trajectory_errors
from DualRep.joints.baseline_runner import baseline_command, prepare_initial_ply, run_baseline
from DualRep.joints.storage import archive_joint_plys
from DualRep.skins.initialization import initialize_skins
from DualRep.skins.temporal import TemporalAppearance
from DualRep.skins.trainer import build_system, make_optimizers, reconstruction_losses, regularization_losses, weighted_loss
from DualRep.utils.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from DualRep.utils.config import load_config
from DualRep.utils.data import StreamingDataset, calibration_format
from DualRep.utils.io import read_gaussian_ply, write_gaussian_ply
from DualRep.utils.memory import BoundedCache


class ContractChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = tiny_config()

    def dataset(self):
        source = self.root/"data"
        source.mkdir()
        specs = []
        for name in ("0.png", "1.png"):
            specs.append(dict(file_path=name, fl_x=10, fl_y=10, transform_matrix=np.eye(4).tolist()))
            for frame in self.config.data.frames:
                (source/str(frame)).mkdir(exist_ok=True)
                Image.new("RGB", (12, 10), (100, 120, 140)).save(source/str(frame)/name)
        (source/"transforms.json").write_text(json.dumps(dict(frames=specs)), encoding="utf-8")
        self.config.data.source_path = str(source)
        return source

    def test_config_inheritance_and_rejected_options(self):
        path = Path(__file__).parents[1]/"configs"/"fixed_neighbors.yaml"
        cfg = load_config(path)
        self.assertEqual(cfg.skins.position["neighbor_mode"], "fixed")
        for overrides in (dict(train=dict(relocation=True)), dict(data=dict(fps=0)),
                          dict(skins=dict(sigma_init=1)), dict(unknown=True), dict(train=dict(lrs=dict(typo=1)))):
            with self.assertRaises(ValueError):
                load_config(overrides=overrides)

    def test_cache_capacity_and_eviction(self):
        cache = BoundedCache(1)
        cache.put(1, "one")
        cache.put(2, "two")
        self.assertIsNone(cache.get(1))
        self.assertEqual(cache.get(2), "two")
        zero = BoundedCache(0)
        zero.put(0, "unused")
        self.assertEqual(len(zero), 0)

    def test_archive_roundtrip_time_and_integrity(self):
        frame = joint_frame([[0, 0, 0], [1, 0, 0]])
        ply_dir = self.root/"ply"
        for f in (10, 12, 14):
            write_gaussian_ply(ply_dir/f"point_cloud_{f}.ply", frame.xyz+f, frame.rotations,
                               frame.log_scales, frame.opacity_logits, frame.features)
        archive_joint_plys(ply_dir, self.root/"joints", [10, 12, 14], 20, graph_k=1)
        from DualRep.joints.sequence import JointSequence
        seq = JointSequence(self.root/"joints", cache_frames=0)
        self.assertAlmostEqual(seq.time(14), .2)
        torch.testing.assert_close(seq.frame(12).features, frame.features)
        seq.verify()
        with (self.root/"joints"/"frames"/"frame_12.pt").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            seq.verify()

    def test_archive_missing_or_changed_identity_never_truncates(self):
        frame = joint_frame([[0, 0, 0], [1, 0, 0]])
        path = self.root/"ply"/"point_cloud_0.ply"
        write_gaussian_ply(path, frame.xyz, frame.rotations, frame.log_scales, frame.opacity_logits, frame.features)
        with self.assertRaises(FileNotFoundError):
            archive_joint_plys(path.parent, self.root/"missing", [0, 1], 10)
        smaller = joint_frame([[0, 0, 0]])
        write_gaussian_ply(path.parent/"point_cloud_1.ply", smaller.xyz, smaller.rotations, smaller.log_scales,
                           smaller.opacity_logits, smaller.features)
        with self.assertRaisesRegex(ValueError, "count"):
            archive_joint_plys(path.parent, self.root/"bad", [0, 1], 10)
        self.assertFalse((self.root/"bad"/"index.json").exists())

    def test_resume_archive_import_repairs_partial_and_reuses_complete_index(self):
        from DualRep.utils.io import atomic_torch, file_hash
        frame = joint_frame([[0, 0, 0], [1, 0, 0]])
        plys, destination = self.root/"ply", self.root/"archive"
        for f in (0, 1):
            write_gaussian_ply(plys/f"point_cloud_{f}.ply", frame.xyz+f, frame.rotations,
                               frame.log_scales, frame.opacity_logits, frame.features)
        atomic_torch(destination/"frames"/"frame_0.pt", {"partial": torch.zeros(1)})
        archive_joint_plys(plys, destination, [0, 1], 10, graph_k=1, resume=True)
        index_hash = file_hash(destination/"index.json")
        archive_joint_plys(plys, destination, [0, 1], 10, graph_k=1, resume=True)
        self.assertEqual(index_hash, file_hash(destination/"index.json"))
        write_gaussian_ply(plys/"point_cloud_1.ply", frame.xyz+100, frame.rotations,
                           frame.log_scales, frame.opacity_logits, frame.features)
        with self.assertRaisesRegex(ValueError, "differs"):
            archive_joint_plys(plys, destination, [0, 1], 10, graph_k=1, resume=True)

    def test_multiframe_seeding_budget_and_determinism(self):
        sequence = archive(self.root/"joints")
        a = initialize_skins(sequence, self.config.skins, 10)
        b = initialize_skins(sequence, self.config.skins, 10)
        self.assertEqual(len(a.xyz), self.config.skins.budget)
        self.assertEqual(torch.unique(a.context["ref_frames"]).tolist(), sequence.frames)
        torch.testing.assert_close(a.xyz, b.xyz)
        for i, f in enumerate(a.context["ref_frames"].tolist()):
            self.assertAlmostEqual(a.times[i].item(), sequence.time(f), places=6)
        self.config.skins.budget = 1
        with self.assertRaisesRegex(ValueError, "budget"):
            initialize_skins(sequence, self.config.skins)

    def test_temporal_equations_bounded_and_unbounded(self):
        for duration in (1.0, None):
            self.config.skins.max_duration = duration
            model = TemporalAppearance(torch.zeros(2, 4, 3), torch.zeros(2, 1),
                                       torch.tensor([[0.], [.2]]), self.config.skins, .2)
            torch.testing.assert_close(model.sigma(), torch.full((2, 1), .1))
            expected = model.gate()+(1-model.gate())*torch.exp(-.5*((.1-model.times)/.1)**2)
            torch.testing.assert_close(model.temporal_opacity(.1), expected)
            with torch.no_grad():
                model.gates.fill_(1)
            self.assertGreater(model.opacity_at(100).min().item(), .49)
            with torch.no_grad():
                model.times[:] = torch.tensor([[-2.], [10.]])
                model.durations.fill_(-100)
            model.project_parameters()
            self.assertTrue(((model.times >= 0) & (model.times <= .2)).all())
            self.assertTrue((model.sigma() >= model.min_sigma).all())

    def test_temporal_gradients_and_disabled_gate(self):
        self.config.skins.marginal_gating = False
        model = TemporalAppearance(torch.zeros(2, 4, 3), torch.zeros(2, 1),
                                   torch.tensor([[0.], [.2]]), self.config.skins, .2)
        self.assertFalse(model.gates.requires_grad)
        gradients = torch.autograd.grad(model.opacity_at(.05).sum(), (model.times, model.durations, model.opacity))
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients))

    def test_optimizer_excludes_joints_and_losses_have_valid_gradients(self):
        sequence = archive(self.root/"joints")
        model = build_system(self.config, sequence)
        before = sequence.frame(0).xyz.clone()
        optimizer, _ = make_optimizers(model, self.config)
        params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertNotIn(id(sequence.frame(0).xyz), params)
        view, state = model.at(1, sequence)
        prediction = torch.rand(3, 12, 12, requires_grad=True)
        terms = reconstruction_losses(prediction, torch.zeros_like(prediction), self.config)
        terms.update(regularization_losses(model, state, .1, model.position.evaluate(0)))
        loss = weighted_loss(terms, self.config)+view.get_covariance().sum()+view.get_xyz.sum()
        gradients = torch.autograd.grad(loss, (prediction, model.position.offset, model.position.rotation), allow_unused=True)
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        torch.testing.assert_close(sequence.frame(0).xyz, before)
        self.assertFalse(optimizer.state)  # No optimizer.step has been executed.

    def test_checkpoint_roundtrip_rng_and_configuration_guard(self):
        sequence = archive(self.root/"joints")
        model = build_system(self.config, sequence)
        optimizer, scheduler = make_optimizers(model, self.config)
        with torch.no_grad():
            model.position.offset.fill_(.5)
        path = self.root/"checkpoint.pt"
        save_checkpoint(path, model, sequence, self.config, optimizer=optimizer, scheduler=scheduler)
        expected = (random.random(), np.random.rand(), torch.rand(2))
        loaded, _, payload = load_checkpoint(path, sequence, expected_config=self.config)
        restore_rng(payload["rng"])
        actual = (random.random(), np.random.rand(), torch.rand(2))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2])
        torch.testing.assert_close(model.at(2, sequence)[0].get_xyz, loaded.at(2, sequence)[0].get_xyz)
        self.assertEqual(payload["step"], 0)
        self.config.skins.position["offset_radius"] = .9
        with self.assertRaisesRegex(ValueError, "configuration"):
            load_checkpoint(path, sequence, expected_config=self.config)

    def test_checkpoint_rejects_other_source_and_strategy_version(self):
        sequence = archive(self.root/"joints")
        path = self.root/"checkpoint.pt"
        save_checkpoint(path, build_system(self.config, sequence), sequence, self.config)
        payload = torch.load(path, weights_only=True)
        payload["position"]["schema_version"] = 99
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_checkpoint(path, sequence)
        payload["source_index_hash"] = "wrong"
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "different joints"):
            load_checkpoint(path, sequence)

    def test_streaming_images_random_initialization_and_no_source_write(self):
        source = self.dataset()
        dataset = StreamingDataset(self.config.data, 0)
        dataset.validate_images()
        self.assertEqual(dataset.image(0, "1.png").shape, (3, 10, 12))
        self.assertEqual(len(dataset.cache), 0)
        self.config.data.random_points = 10
        path, metadata = prepare_initial_ply(self.config, self.root/"run", "transforms")
        self.assertTrue(path.exists())
        self.assertEqual(metadata["initialization_source"], "random")
        self.assertFalse((source/"points3d.ply").exists())
        self.config.data.ply_path = str(path)
        _, real = prepare_initial_ply(self.config, self.root/"other", "transforms")
        self.assertEqual(real["initialization_source"], "real_ply")

    def test_missing_calibration_images_and_corrupt_ply_are_explicit(self):
        with self.assertRaises(FileNotFoundError):
            calibration_format(self.root)
        source = self.dataset()
        (source/"2"/"0.png").unlink()
        with self.assertRaises(FileNotFoundError):
            StreamingDataset(self.config.data).validate_images()
        (source/"points3d.ply").write_bytes(b"corrupt")
        with self.assertRaises(Exception):
            prepare_initial_ply(self.config, self.root/"run", "transforms")

    def test_baseline_command_protects_managed_flags(self):
        command = baseline_command(self.config, self.root/"run", executable="chosen-python")
        self.assertEqual(command[0], "chosen-python")
        self.assertEqual(command[command.index("--training_mode")+1], "1")
        self.assertEqual(command[command.index("--data_device")+1], "cpu")
        for flag in ("--training_mode=0", "--training_mod", "-sother-source"):
            self.config.joints.baseline_args = [flag]
            with self.assertRaisesRegex(ValueError, "override"):
                baseline_command(self.config, self.root/"run")

    def test_strategy_options_are_private_and_validated_when_selected(self):
        from DualRep.skins.positions.local_anchor.config import LocalAnchorConfig
        self.config.skins.position = dict(unknown_private_option=1)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            LocalAnchorConfig.from_options(self.config.skins.position)
        self.config.skins.strategy = "future_strategy"
        self.config.skins.position = dict(a_future_option=1)
        self.config.validate()  # Shared config does not require any A-specific fields.
        with self.assertRaisesRegex(ValueError, "integers"):
            load_config(overrides=dict(data=dict(frame_step=.5)))

    def test_optimizer_state_roundtrip_without_any_parameter_update(self):
        sequence = archive(self.root/"joints")
        model = build_system(self.config, sequence)
        optimizer, scheduler = make_optimizers(model, self.config)
        parameter = optimizer.param_groups[0]["params"][0]
        optimizer.state[parameter] = dict(step=torch.tensor(3.), exp_avg=torch.ones_like(parameter)*.25,
                                        exp_avg_sq=torch.ones_like(parameter)*.5)
        snapshot = parameter.detach().clone()
        path = self.root/"moments.pt"
        save_checkpoint(path, model, sequence, self.config, step=3, optimizer=optimizer, scheduler=scheduler)
        restored, _, payload = load_checkpoint(path, sequence)
        other, other_scheduler = make_optimizers(restored, self.config)
        other.load_state_dict(payload["optimizer"])
        other_scheduler.load_state_dict(payload["scheduler"])
        loaded_parameter = other.param_groups[0]["params"][0]
        torch.testing.assert_close(other.state[loaded_parameter]["exp_avg"], torch.full_like(parameter, .25))
        torch.testing.assert_close(loaded_parameter, snapshot)

    def test_camera_metadata_and_second_view_selection_without_cuda(self):
        self.dataset()
        dataset = StreamingDataset(self.config.data)
        import types
        stub = types.ModuleType("scene.cameras")
        stub.Camera = lambda **kwargs: SimpleCamera(**kwargs)
        class SimpleCamera:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        with mock.patch.dict("sys.modules", {"scene": types.ModuleType("scene"), "scene.cameras": stub}):
            camera, image = dataset.camera(0, "1.png", "cpu")
        self.assertEqual(camera.uid, 1)
        self.assertEqual(image.shape, (3, 10, 12))

    def test_mocked_joints_process_and_missing_frame_failure(self):
        self.dataset()
        self.config.train.device = "cuda"
        self.config.data.random_points = 10
        frame = joint_frame([[0, 0, 0], [1, 0, 0]])
        def fake_process(command, cwd, env, check):
            track = Path(command[command.index("--motion_folder")+1])/"ckt"
            for f in self.config.data.frames:
                write_gaussian_ply(track/f"point_cloud_{f}.ply", frame.xyz+f, frame.rotations,
                                   frame.log_scales, frame.opacity_logits, frame.features)
        run_baseline(self.config, self.root/"run", executor=fake_process)
        with self.assertRaises(FileNotFoundError):
            run_baseline(self.config, self.root/"missing", executor=lambda *a, **kw: None)

    def test_known_trajectory_and_geometry_metrics_and_missing_reference(self):
        reference = np.zeros((3, 2, 3))
        prediction = reference+np.array([1., 0, 0])
        result = trajectory_errors(prediction, reference, [0, .1, .2], threshold=.5)
        self.assertEqual(result["mean"], 1.)
        self.assertEqual(result["velocity_error"], 0.)
        self.assertEqual(result["pck"], 0.)
        missing = trajectory_errors(prediction, reference, [0, .1, .2], np.zeros((3, 2), bool))
        self.assertIsNone(missing["mean"])
        cloud = point_cloud_errors(np.array([[0., 0, 0]]), np.array([[1., 0, 0]]), .5)
        self.assertEqual(cloud["chamfer"], 1.)
        self.assertEqual(cloud["fscore"], 0.)
        self.assertIsNone(point_cloud_errors(np.empty((0, 3)), np.ones((1, 3)))["chamfer"])
        self.assertEqual(depth_errors([2., 0], [1., 0])["mae"], 1.)
        self.assertEqual(silhouette_iou([True, False], [True, True]), .5)

    def test_dry_run_never_invokes_training(self):
        from DualRep.train import main
        with mock.patch("subprocess.run", side_effect=AssertionError("must not spawn")), contextlib.redirect_stdout(io.StringIO()):
            main(["--run", str(self.root/"absent"), "--source", "nonexistent", "--dry-run"])
        self.assertFalse((self.root/"absent").exists())
