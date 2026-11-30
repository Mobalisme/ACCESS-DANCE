"""Meaningful data-integrity and packed-sequence tests; no project outputs."""
from pathlib import Path
import io
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import access_dance_04_gru as baseline


class DataIntegrityTests(unittest.TestCase):
    def pose(self, frames):
        raw = np.zeros((len(frames), 33, 3))
        raw[:, 11, 0], raw[:, 12, 0] = -0.15, 0.15
        raw[:, 15, 1] = np.asarray(frames) / 100
        return raw, np.ones((len(frames), 33))

    def test_short_segments_and_exclusive_end(self):
        frames = np.arange(40)
        raw, vis = self.pose(frames)
        features, quality = baseline.make_features(frames, raw, vis, 10, 25, 30, 0.5)
        self.assertEqual(features.shape, (15, len(baseline.JOINTS) * 8))
        self.assertEqual(quality["detected_frames"], 15)
        reshaped = features.reshape(15, len(baseline.JOINTS), 8)
        self.assertAlmostEqual(float(reshaped[-1, baseline.JOINTS.index(15), 1]), 0.24 / 0.3, places=5)

    def test_missing_frames_remain_masked_and_velocity_does_not_bridge(self):
        frames = np.array([0, 2, 3])
        raw, vis = self.pose(frames)
        raw[2, 15] = np.nan
        vis[2, 16] = np.nan
        features, _ = baseline.make_features(frames, raw, vis, 0, 4, 30, 0.5)
        self.assertTrue(np.isfinite(features).all())
        sequence = features.reshape(4, len(baseline.JOINTS), 8)
        self.assertTrue(np.all(sequence[1, :, :6] == 0))
        self.assertTrue(np.all(sequence[1, :, 7] == 0))
        self.assertTrue(np.all(sequence[2, :, 3:6] == 0))
        self.assertEqual(sequence[3, baseline.JOINTS.index(15), 7], 0)
        self.assertEqual(sequence[3, baseline.JOINTS.index(16), 7], 0)

    def test_duplicate_landmarks_rejected(self):
        rows = np.zeros((33, 6))
        rows[:, 1] = np.arange(33)
        rows[-1, 1] = 31
        archive = io.BytesIO()
        np.savez(archive, data=rows)
        archive.seek(0)
        with self.assertRaises(ValueError):
            baseline.read_raw(archive)

    def test_split_is_per_class_and_does_not_share_frames(self):
        rows = [dict(clip_id=str(i), source_id="video", manual_label=label, start=i * 20, stop=i * 20 + 15)
                for i, label in enumerate(["a", "a", "b", "b"])]
        self.assertEqual(baseline.split_segments(rows, ["a", "b"]).tolist(), ["train", "validation", "train", "validation"])
        rows[1]["start"] = 10
        with self.assertRaises(ValueError):
            baseline.split_segments(rows, ["a", "b"])

    def test_single_example_class_rejected(self):
        rows = [dict(clip_id="one", source_id="video", manual_label="a", start=0, stop=15)]
        with self.assertRaises(ValueError):
            baseline.split_segments(rows, ["a"])

    def test_statistics_exclude_padding(self):
        features = np.array([[[1.0], [3.0], [999.0]], [[5.0], [999.0], [999.0]]], dtype=np.float32)
        mean, scale = baseline.training_statistics(features, np.array([2, 1]))
        self.assertAlmostEqual(float(mean[0]), 3.0)
        self.assertAlmostEqual(float(scale[0]), float(np.std([1.0, 3.0, 5.0])), places=5)

    def test_padding_does_not_change_prediction(self):
        torch.manual_seed(42)
        model = baseline.SegmentGRU(4, 8, 2).eval()
        x = torch.randn(2, 15, 4)
        lengths = torch.tensor([15, 7])
        extended = torch.cat([x, torch.randn(2, 8, 4) * 999], dim=1)
        extended[1, 7:] = 1234
        with torch.no_grad():
            expected = model(x, lengths)
            actual = model(extended, lengths)
        torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
