import ast
import contextlib
import copy
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from DualRep.joints.resume import FORMAT, JointCheckpoint, read_resume, validate_completed
from DualRep.utils.io import PROJECT_ROOT, file_hash


class SyntheticGaussian:
    """Baseline capture/restore methods with CPU-only setup and no update operations."""
    def __init__(self, count=3):
        self.active_sh_degree = 1
        for name, shape in (("_xyz", (count, 3)), ("_features_dc", (count, 1, 3)),
                            ("_features_rest", (count, 3, 3)), ("_scaling", (count, 3)),
                            ("_rotation", (count, 4)), ("_opacity", (count, 1))):
            setattr(self, name, nn.Parameter(torch.randn(shape)))
        self.max_radii2D = torch.arange(count, dtype=torch.float32)
        self.spatial_lr_scale = 1.25
        self.kernel_sum, self.last_frame_points = count, count
        self.training_setup_t1(SimpleNamespace())

    @property
    def get_xyz(self):
        return self._xyz

    def training_setup_t1(self, opt):
        names = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
        self.optimizer = torch.optim.Adam([dict(params=[getattr(self, n)], lr=.01, name=n) for n in names])
        self.xyz_gradient_accum = torch.zeros(len(self._xyz), 1)
        self.denom = torch.zeros(len(self._xyz), 1)


# Exercise the actual baseline methods without importing its CUDA-dependent module.
tree = ast.parse((PROJECT_ROOT/"scene"/"gaussian_model.py").read_text(encoding="utf-8"))
definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GaussianModel")
methods = [node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in ("capture", "restore")]
namespace = {}
exec(compile(ast.Module(body=methods, type_ignores=[]), "baseline_capture_restore", "exec"), namespace)
SyntheticGaussian.capture, SyntheticGaussian.restore = namespace["capture"], namespace["restore"]


class SyntheticScene:
    def __init__(self, order=("a", "b", "c")):
        self.train = [SimpleNamespace(image_name=name) for name in order]
        self.test = [SimpleNamespace(image_name="held_out")]

    def getTrainCameras(self):
        return self.train

    def getTestCameras(self):
        return self.test


class Stage1ResumeChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        source = self.root/"data"
        for f in range(3):
            (source/str(f)).mkdir(parents=True)
            (source/str(f)/"a.png").write_bytes(b"synthetic-input-file-identity")
        initial = self.root/"initial.ply"
        initial.write_bytes(b"synthetic-initial-ply-identity")
        self.args = SimpleNamespace(source_path=str(source), model_path=str(self.root/"run"/"stage1"),
            motion_folder=str(self.root/"run"/"stage1"/"track"), ply_path=str(initial), quiet=False,
            frame_st=0, frame_ed=3, frame_step=1, training_mode=1, iterations=5, subseq_iters=4,
            sh_degree=1, position_lr_init_t1=.01)
        self.directory = self.root/"run"/"stage1"/"checkpoints"
        self.opt = SimpleNamespace(iterations=5)
        self.pipe = SimpleNamespace(debug=False, separate_sh=True)
        self.graph = SimpleNamespace()
        self.warp = SimpleNamespace(xyz_velocity=torch.zeros(3, 3), stFrame_=0, edFrame_=3, step_=1)

    def controller(self, resume=None, args=None, directory=None):
        return JointCheckpoint(args or self.args, directory or self.directory, every=2, resume=resume)

    def complete_first(self):
        model, scene, controller = SyntheticGaussian(), SyntheticScene(), self.controller()
        controller.begin_frame(model, scene, self.opt, self.pipe, self.graph, self.warp, 0)
        self.graph.regular_xyz = model.get_xyz.detach().clone()
        self.graph.indices_ = torch.tensor([[1], [2], [0]])
        self.graph.graph_weights_ = torch.ones(3, 1, 1)
        self.graph.prev_diff = torch.ones(3, 1, 3)*.3
        self.warp.xyz_velocity = torch.ones(3, 3)*.25
        path = Path(self.args.motion_folder)/"ckt"/"point_cloud_0.ply"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"completed-frame-zero")
        controller.complete_frame(model, scene, self.opt, self.pipe, self.graph, self.warp, 0)
        return controller, model, scene

    def test_midframe_restore_densified_shape_adam_graph_sampler_and_rng(self):
        controller = self.controller()
        scene = SyntheticScene()
        controller.begin_frame(SyntheticGaussian(3), scene, self.opt, self.pipe, self.graph, self.warp, 0)
        # Simulate densification and an already-populated optimizer without executing any update.
        model = SyntheticGaussian(5)
        model.active_sh_degree = 2
        model.xyz_gradient_accum.fill_(.7)
        model.denom.fill_(3)
        parameter = model.optimizer.param_groups[0]["params"][0]
        model.optimizer.state[parameter] = dict(step=torch.tensor(2.), exp_avg=torch.ones_like(parameter)*.2,
                                                exp_avg_sq=torch.ones_like(parameter)*.4)
        self.graph.regular_xyz = torch.ones(5, 3)*9
        self.warp.xyz_velocity = torch.ones(5, 3)*.1
        self.pipe.debug = True
        remaining = [scene.train[1], scene.train[0]]
        controller.after_iteration(model, scene, self.opt, self.pipe, self.graph, self.warp, 0, 2, remaining, .42)
        path = self.directory/"latest.pt"
        expected_camera = remaining[random.randint(0, len(remaining)-1)].image_name
        expected_numpy, expected_torch = np.random.rand(), torch.rand(3)
        restored = self.controller(path)
        new_graph, new_warp = SimpleNamespace(), SimpleNamespace()
        restored.restore_context(new_graph, new_warp, "cpu")
        fresh_model, fresh_scene = SyntheticGaussian(2), SyntheticScene(("c", "a", "b"))
        iteration, stack, ema = restored.begin_frame(fresh_model, fresh_scene, self.opt, self.pipe,
                                                     new_graph, new_warp, 0)
        self.assertEqual(iteration, 2)
        self.assertAlmostEqual(ema, .42)
        self.assertEqual([c.image_name for c in fresh_scene.train], ["a", "b", "c"])
        self.assertEqual([c.image_name for c in stack], ["b", "a"])
        self.assertEqual(stack[random.randint(0, len(stack)-1)].image_name, expected_camera)
        self.assertEqual(np.random.rand(), expected_numpy)
        torch.testing.assert_close(torch.rand(3), expected_torch)
        self.assertEqual(fresh_model._xyz.shape, (5, 3))
        self.assertTrue(fresh_model._xyz.is_leaf and fresh_model._xyz.requires_grad)
        self.assertEqual(fresh_model.active_sh_degree, 2)
        self.assertEqual(fresh_model.last_frame_points, 5)
        torch.testing.assert_close(fresh_model._xyz, model._xyz)
        torch.testing.assert_close(fresh_model.xyz_gradient_accum, model.xyz_gradient_accum)
        torch.testing.assert_close(fresh_model.denom, model.denom)
        torch.testing.assert_close(fresh_model.max_radii2D, model.max_radii2D)
        loaded_parameter = fresh_model.optimizer.param_groups[0]["params"][0]
        torch.testing.assert_close(fresh_model.optimizer.state[loaded_parameter]["exp_avg"], torch.full_like(parameter, .2))
        torch.testing.assert_close(new_graph.regular_xyz, self.graph.regular_xyz)
        torch.testing.assert_close(new_warp.xyz_velocity, self.warp.xyz_velocity)

    def test_frame_complete_restores_context_before_next_scene_and_skips_prefix(self):
        self.complete_first()
        expected_order = list(range(5))
        random.shuffle(expected_order)
        expected_torch = torch.rand(2)
        controller = self.controller(self.directory/"latest.pt")
        self.assertTrue(controller.skip_frame(0))
        self.assertFalse(controller.skip_frame(1))
        graph, warp = SimpleNamespace(), SimpleNamespace()
        controller.restore_context(graph, warp, "cpu")
        order = list(range(5))
        random.shuffle(order)
        self.assertEqual(order, expected_order)
        torch.testing.assert_close(torch.rand(2), expected_torch)
        torch.testing.assert_close(graph.prev_diff, self.graph.prev_diff)
        torch.testing.assert_close(warp.xyz_velocity, self.warp.xyz_velocity)
        opt = SimpleNamespace(iterations=4)
        progress = controller.begin_frame(SyntheticGaussian(), SyntheticScene(), opt, self.pipe, graph, warp, 1)
        self.assertEqual(progress, (0, None, 0.0))
        _, payload = read_resume(self.directory/"latest.pt")
        self.assertEqual(payload["phase"], "in_frame")
        self.assertEqual(payload["frame"], 1)
        self.assertEqual([r["frame"] for r in payload["completed"]], [0])

    def test_final_iteration_resume_performs_only_frame_finalization(self):
        controller, model, scene = self.controller(), SyntheticGaussian(), SyntheticScene()
        controller.begin_frame(model, scene, self.opt, self.pipe, self.graph, self.warp, 0)
        controller.after_iteration(model, scene, self.opt, self.pipe, self.graph, self.warp, 0, 5, [], .1)
        resumed = self.controller(self.directory/"latest.pt")
        iteration, _, _ = resumed.begin_frame(SyntheticGaussian(), scene, self.opt, self.pipe, self.graph, self.warp, 0)
        self.assertEqual(list(range(iteration+1, self.opt.iterations+1)), [])

    def test_resume_rejects_changed_data_arguments_and_prefix_files(self):
        self.complete_first()
        path = self.directory/"latest.pt"
        args = copy.copy(self.args)
        args.iterations = 99
        with self.assertRaisesRegex(ValueError, "differ"):
            self.controller(path, args=args)
        data = Path(self.args.source_path)/"1"/"a.png"
        stat = data.stat()
        data.write_bytes(b"different-input")
        with self.assertRaisesRegex(ValueError, "differ"):
            self.controller(path)
        data.write_bytes(b"synthetic-input-file-identity")
        import os
        os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        (Path(self.args.motion_folder)/"ckt"/"point_cloud_0.ply").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.controller(path)

    def test_branch_copies_verified_prefix_and_rejects_newer_target_results(self):
        self.complete_first()
        _, payload = read_resume(self.directory/"latest.pt")
        target = self.root/"branch"/"stage1"/"track"
        validate_completed(payload, target, copy_prefix=True)
        self.assertEqual(file_hash(target/"ckt"/"point_cloud_0.ply"), payload["completed"][0]["sha256"])
        (target/"ckt"/"point_cloud_2.ply").write_bytes(b"newer")
        with self.assertRaisesRegex(ValueError, "newer"):
            validate_completed(payload, target)

    def test_failed_atomic_save_preserves_previous_checkpoint(self):
        model, scene, controller = SyntheticGaussian(), SyntheticScene(), self.controller()
        controller.begin_frame(model, scene, self.opt, self.pipe, self.graph, self.warp, 0)
        old_hash = file_hash(self.directory/"latest.pt")
        with mock.patch("torch.save", side_effect=OSError("simulated write failure")):
            with self.assertRaises(OSError):
                controller.after_iteration(model, scene, self.opt, self.pipe, self.graph, self.warp, 0, 2, [], .1)
        self.assertEqual(old_hash, file_hash(self.directory/"latest.pt"))

    def test_cli_3dgs_aliases_and_checkpoint_stage_routing(self):
        from DualRep.train import main, parser
        for source_flag, output_flag in (("-s", "-m"), ("--source_path", "--model_path"), ("--source", "--run")):
            args = parser().parse_args([source_flag, "dataset", output_flag, "run"])
            self.assertEqual(args.source_path, "dataset")
            self.assertEqual(args.model_path, Path("run"))
        self.complete_first()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["-s", self.args.source_path, "-m", str(self.root/"new"), "--resume", str(self.directory/"latest.pt"), "--dry-run"])
        report = json.loads(output.getvalue())
        self.assertEqual(report["resume_format"], FORMAT)
        self.assertIn("DualRep.joints.stage1", report["baseline_command"])
        self.assertIn("--resume", report["baseline_command"])
        skin = self.root/"skin.pt"
        torch.save(dict(format="DualRep-skins", version=1), skin)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["-s", self.args.source_path, "-m", str(self.root/"new"), "--resume", str(skin), "--dry-run"])
        self.assertIsNone(json.loads(output.getvalue())["baseline_command"])
        self.assertFalse((self.root/"new").exists())

    def test_stage1_wrapper_targets_local_fork_without_executing_baseline(self):
        from DualRep.joints.stage1 import main
        with mock.patch("runpy.run_path") as run:
            main(["--checkpoint-dir", str(self.directory), "--checkpoint-every", "2", "--", "--training_mode", "1"])
        self.assertEqual(run.call_args.args[0], str(PROJECT_ROOT/"DualRep"/"joints"/"baseline_train.py"))
        self.assertTrue(callable(run.call_args.kwargs["init_globals"]["_joint_checkpoint_factory"]))

    def test_all_resume_routes_joints_then_archive_then_fresh_skins(self):
        from DualRep.train import main
        from DualRep.utils.io import atomic_json
        path = self.root/"resume_kind.pt"
        torch.save(dict(format=FORMAT, version=1), path)
        target = self.root/"routed"
        atomic_json(target/"stage1"/"manifest.json", {"mocked": True})
        with mock.patch("DualRep.joints.baseline_runner.run_baseline", return_value=self.root/"mock_plys") as baseline, \
             mock.patch("DualRep.joints.storage.archive_joint_plys") as archive, \
             mock.patch("DualRep.joints.sequence.JointSequence") as sequence, \
             mock.patch("DualRep.skins.trainer.train_skins") as skins:
            main(["-s", self.args.source_path, "-m", str(target), "--resume", str(path)])
        self.assertEqual(baseline.call_args.kwargs["resume"], path)
        self.assertTrue(archive.call_args.kwargs["resume"])
        self.assertIsNone(skins.call_args.args[-1])  # A stage1 payload is never passed into skins restore.

    def test_local_hooks_have_safe_boundary_order(self):
        source = ast.parse((PROJECT_ROOT/"DualRep"/"joints"/"baseline_train.py").read_text(encoding="utf-8"))
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "training_joint")
        calls = {node.func.attr: node.lineno for node in ast.walk(function)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertGreater(calls["after_iteration"], calls["zero_grad"])
        self.assertGreater(calls["complete_frame"], calls["regular_term_setup"])
        assignments = [n for n in source.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "joint_checkpoint" for t in n.targets)]
        self.assertEqual(len(assignments), 1)
        self.assertIsNone(assignments[0].value.value)

    def test_root_train_matches_git_baseline_and_joint_objective_preserved_in_local_fork(self):
        import hashlib
        provenance = json.loads((PROJECT_ROOT/"DualRep"/"joints"/"baseline_provenance.json").read_text())
        raw = (PROJECT_ROOT/"train.py").read_bytes()
        # Git stores LF; this Windows checkout uses core.autocrlf=true (CRLF).
        self.assertEqual(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), provenance["source_sha256"])
        original = ast.parse(raw.decode("utf-8"))
        local = ast.parse((PROJECT_ROOT/"DualRep"/"joints"/"baseline_train.py").read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(n, ast.Name) and n.id in ("joint_checkpoint", "_joint_checkpoint_factory") for n in ast.walk(original)))
        class StripCheckpointHooks(ast.NodeTransformer):
            def visit_If(self, node):
                if ast.unparse(node.test) == "joint_checkpoint is not None":
                    return None
                return self.generic_visit(node)
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Name) and node.func.id == "tqdm":
                    node.keywords = [kw for kw in node.keywords if kw.arg not in ("initial", "total")]
                return node
        for name in provenance["copied_functions"]:
            upstream = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == name)
            fork = next(n for n in local.body if isinstance(n, ast.FunctionDef) and n.name == name)
            if name == "training_joint":
                fork = StripCheckpointHooks().visit(copy.deepcopy(fork))
            self.assertEqual(ast.dump(upstream, include_attributes=False), ast.dump(fork, include_attributes=False))
