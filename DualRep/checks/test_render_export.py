import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

from DualRep.checks.support import archive, tiny_config
from DualRep.skins.trainer import build_system
from DualRep.utils.checkpoint import save_checkpoint
from DualRep.utils.io import PROJECT_ROOT, read_gaussian_ply
from DualRep.utils.legacy_export import validate_legacy_frames


class RenderExportChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = tiny_config()

    def test_actual_baseline_renderer_contract_with_synthetic_rasterizer(self):
        sequence = archive(self.root/"joints")
        model = build_system(self.config, sequence)
        view, _ = model.at(1, sequence)
        backend = types.ModuleType("diff_gaussian_rasterization")
        backend.GaussianRasterizationSettings = lambda **kw: SimpleNamespace(**kw)
        calls = []
        class FakeRasterizer:
            def __init__(self, raster_settings):
                self.settings = raster_settings
            def __call__(self, **kw):
                calls.append(kw)
                n = len(kw["means3D"])
                shape = kw["cov3D_precomp"] if kw["cov3D_precomp"] is not None else kw["scales"]
                image = (kw["means3D"].sum()+kw["opacities"].sum()+shape.sum()).expand(3, 4, 4)
                return (image, torch.ones(n), *[torch.zeros(n) for _ in range(11)])
        backend.GaussianRasterizer = FakeRasterizer
        scene_stub, gaussian_stub = types.ModuleType("scene"), types.ModuleType("scene.gaussian_model")
        gaussian_stub.GaussianModel = object
        zeros_like = torch.zeros_like
        def cpu_zeros_like(tensor, **kwargs):
            kwargs.pop("device", None)
            return zeros_like(tensor, **kwargs)
        spec = importlib.util.spec_from_file_location("_dualrep_renderer_contract", PROJECT_ROOT/"gaussian_renderer"/"__init__.py")
        native = importlib.util.module_from_spec(spec)
        camera = SimpleNamespace(FoVx=1., FoVy=1., image_height=4, image_width=4,
            world_view_transform=torch.eye(4), full_proj_transform=torch.eye(4), camera_center=torch.tensor([0., 0., -2.]))
        with mock.patch.dict(sys.modules, {"diff_gaussian_rasterization": backend, "scene": scene_stub,
                                          "scene.gaussian_model": gaussian_stub}), mock.patch("torch.zeros_like", cpu_zeros_like):
            spec.loader.exec_module(native)
            for covariance, separate_sh, convert_sh in ((False, True, False), (True, False, True)):
                pipe = SimpleNamespace(compute_cov3D_python=covariance, separate_sh=separate_sh,
                                       convert_SHs_python=convert_sh, debug=False)
                result = native.render(camera, view, pipe, torch.ones(3))
                gradient = torch.autograd.grad(result["render"].sum(), model.position.offset, retain_graph=True)[0]
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertEqual(calls[0]["dc"].shape, (12, 1, 3))
        self.assertEqual(calls[1]["cov3D_precomp"].shape, (12, 6))

    def test_evaluation_export_and_legacy_metadata_without_cuda(self):
        sequence = archive(self.root/"joints")
        source = self.root/"data"
        (source/"0").mkdir(parents=True)
        Image.new("RGB", (12, 10)).save(source/"0"/"0.png")
        (source/"transforms.json").write_text(json.dumps(dict(frames=[dict(file_path="0.png", fl_x=10,
            fl_y=10, transform_matrix=np.eye(4).tolist())])), encoding="utf-8")
        self.config.data.source_path = str(source)
        checkpoint = self.root/"checkpoint.pt"
        model = build_system(self.config, sequence)
        save_checkpoint(checkpoint, model, sequence, self.config)
        from DualRep.evaluate import main
        output = self.root/"export"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--checkpoint", str(checkpoint), "--joints", str(sequence.directory),
                  "--output", str(output), "--export-legacy"])
        for frame in sequence.frames:
            loaded = read_gaussian_ply(output/"ckt"/f"point_cloud_{frame}.ply")
            view, _ = model.at(frame, sequence)
            torch.testing.assert_close(loaded.xyz, view.get_xyz)
            torch.testing.assert_close(loaded.opacity_logits.sigmoid(), view.get_opacity)
            torch.testing.assert_close(loaded.features, view.get_features)
        namespace = eval((output/"cfg_args").read_text(encoding="utf-8"), {"Namespace": argparse.Namespace})
        self.assertEqual(namespace.model_path, output.as_posix())
        self.assertTrue((output/"point_cloud"/"iteration_0"/"point_cloud.ply").is_file())
        self.assertTrue((output/"input.ply").is_file())
        camera = json.loads((output/"cameras.json").read_text())[0]
        self.assertEqual(camera["fx"], 10)
        report = json.loads((output/"metrics.json").read_text())
        self.assertIsNone(report["surface_accuracy"])
        self.assertIsNone(report["trajectory_accuracy"])
        self.assertEqual(len(report["frame_diagnostics"]), 3)
        metadata = json.loads((output/"sequence.json").read_text())
        self.assertEqual(metadata["end_exclusive"], 3)
        self.assertTrue(metadata["point_directory"].endswith("/"))

    def test_legacy_export_rejects_nonuniform_frame_sequence(self):
        with self.assertRaises(ValueError):
            validate_legacy_frames([0, 2, 5])
