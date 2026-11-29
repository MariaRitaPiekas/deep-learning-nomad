"""CPU unit tests only: never instantiate NoMaD or perform optimizer updates."""
import csv
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from baseline_manual import FixedSamples, TrainRecorder, per_example_metrics, trim_csv


class TestResults(unittest.TestCase):
    def test_metrics_and_meter_scale(self):
        truth = torch.zeros(2, 8, 2)
        prediction = {"gc_actions": torch.ones_like(truth),
                      "uc_actions": -torch.ones_like(truth), "gc_distance": torch.tensor([[3.], [5.]])}
        result = per_example_metrics(prediction, truth, torch.tensor([1., 2.]), torch.tensor([1., 0.]), 0.25)
        self.assertTrue(torch.equal(result["distance_sq_error_steps2"], torch.tensor([4., 9.])))
        self.assertTrue(torch.equal(result["gc_mse_normalized"], torch.ones(2)))
        self.assertAlmostEqual(float(result["gc_ade_m"][0]), math.sqrt(2) * 0.25, places=6)
        self.assertAlmostEqual(float(result["uc_fde_m"][0]), math.sqrt(2) * 0.25, places=6)
        self.assertEqual(result["action_valid"].tolist(), [1, 0])

    def test_weighted_training_means_and_resume_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            recorder = TrainRecorder(folder, 1, 0, [4, 1], 1e-4)
            for value in [1.0, 6.0]:
                for key in ["total_loss", "dist_loss", "diffusion_loss"]:
                    recorder.log({key: value})
            self.assertEqual(recorder.means()["total_loss"], 2.0)
            trim_csv(folder / "train_batches.csv", 0)
            with (folder / "train_batches.csv").open() as f:
                self.assertEqual(list(csv.DictReader(f)), [])

    def test_nonfinite_loss_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = TrainRecorder(Path(tmp), 1, 0, [1], 0.0)
            with self.assertRaises(RuntimeError):
                recorder.log({"total_loss": float("nan")})

    def test_fixed_goals_do_not_change_global_random_state(self):
        class RandomDataset:
            def __len__(self):
                return 3

            def __getitem__(self, index):
                return (np.random.randint(1000000), random.random())

        dataset = FixedSamples(RandomDataset(), 12345)
        np.random.seed(9); random.seed(9)
        expected = np.random.random(), random.random()
        np.random.seed(9); random.seed(9)
        first = dataset[1]
        self.assertEqual(dataset[1], first)
        self.assertEqual((np.random.random(), random.random()), expected)


if __name__ == "__main__":
    unittest.main()
