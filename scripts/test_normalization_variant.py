"""Validate the normalization ablation on CPU; no optimizer updates or training run."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from diffusers.training_utils import EMAModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workspaces/experiments/train"))
from vint_train.models.nomad.nomad_vint import NoMaD_ViNT

spec = importlib.util.spec_from_file_location(
    "baseline_nomad_vint_for_test", ROOT / "workspaces/baseline/train/vint_train/models/nomad/nomad_vint.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def model_kwargs():
    return dict(context_size=3, obs_encoding_size=256, mha_num_attention_heads=4,
                mha_num_attention_layers=4, mha_ff_dim_factor=4)


class TestNormalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(0)
        cls.original = reference.NoMaD_ViNT(**model_kwargs())
        torch.manual_seed(0)
        cls.batch = NoMaD_ViNT(**model_kwargs(), vision_norm="batch")

    def test_only_visual_normalization_changes(self):
        for name in ("obs_encoder", "goal_encoder"):
            original = list(getattr(self.original, name).modules())
            changed = list(getattr(self.batch, name).modules())
            self.assertEqual(sum(isinstance(m, nn.GroupNorm) for m in original), 49)
            self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in changed), 49)
            self.assertFalse(any(isinstance(m, nn.GroupNorm) for m in changed))
            self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in original))
            for layer in changed:
                if isinstance(layer, nn.BatchNorm2d):
                    self.assertEqual(layer.eps, 1e-5)
                    self.assertTrue(layer.track_running_stats)
                    self.assertAlmostEqual(layer.momentum, 0.01)
        # Affine parameters and every other initial weight match the baseline seed.
        a, b = dict(self.original.named_parameters()), dict(self.batch.named_parameters())
        self.assertEqual(set(a), set(b))
        for name in a:
            self.assertTrue(torch.equal(a[name], b[name]), name)
        self.assertEqual(sum(p.numel() for p in self.original.parameters()),
                         sum(p.numel() for p in self.batch.parameters()))

    def test_forward_mask_and_batch_statistics(self):
        obs, goal = torch.randn(2, 12, 96, 96), torch.randn(2, 3, 96, 96)
        layer = next(m for m in self.batch.obs_encoder.modules() if isinstance(m, nn.BatchNorm2d))
        before = layer.num_batches_tracked.item()
        self.batch.train()
        with torch.no_grad():
            encoded = self.batch(obs, goal, torch.tensor([0, 1]))
        self.assertEqual(encoded.shape, (2, 256))
        self.assertTrue(torch.isfinite(encoded).all())
        self.assertEqual(layer.num_batches_tracked.item(), before + 1)
        self.batch.eval()
        before = layer.num_batches_tracked.item()
        with torch.no_grad():
            a = self.batch(obs, goal, torch.ones(2, dtype=torch.long))
            b = self.batch(obs, goal.flip(0), torch.ones(2, dtype=torch.long))
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertEqual(layer.num_batches_tracked.item(), before)

    def test_ema_copies_current_batchnorm_buffers(self):
        # Establish the behavior of the exact installed diffusers EMA implementation.
        model = nn.Sequential(nn.BatchNorm2d(2))
        ema = EMAModel(model=model, power=0.75)
        with torch.no_grad():
            model[0].running_mean.fill_(3)
            model[0].running_var.fill_(7)
            model[0].num_batches_tracked.fill_(12)
        ema.step(model)
        self.assertTrue(torch.equal(ema.averaged_model[0].running_mean, model[0].running_mean))
        self.assertTrue(torch.equal(ema.averaged_model[0].running_var, model[0].running_var))
        self.assertEqual(ema.averaged_model[0].num_batches_tracked.item(), 12)
        self.assertFalse(ema.averaged_model.training)

    def test_inference_helper_respects_recorded_normalization(self):
        from evaluate_inference import make_model
        model = make_model(ROOT / "workspaces/experiments/train", "cpu", vision_norm="batch")
        self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in model.vision_encoder.modules()), 98)
        self.assertFalse(any(isinstance(m, nn.GroupNorm) for m in model.vision_encoder.modules()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 19049675)

    def test_baseline_code_is_unchanged(self):
        import baseline_manual as runner
        old = runner.SOURCE
        try:
            runner.SOURCE = ROOT / "workspaces/baseline/train"
            config = json.loads((ROOT / "results/baseline/original-seed0/test-seed12345-batch16/config.json").read_text())
            self.assertEqual(runner.source_digest(), config["source_sha256"])
        finally:
            runner.SOURCE = old


if __name__ == "__main__":
    unittest.main()
