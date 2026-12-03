import unittest

from original_split import original_split


def record(frame, group, role="train"):
    return {"frame": frame, "group": group, "split": role}


class OriginalSplitTests(unittest.TestCase):
    def test_manifest_validation_has_priority(self):
        splits, audit = original_split([
            record(100, "fit"), record(300, "wave_2"),
            record(600, "dev_group", " Validation "), record(800, "independent", "test"),
        ])
        self.assertEqual([row["frame"] for row in splits["dev"]], [600])
        self.assertEqual([row["frame"] for row in splits["train"]], [100, 300])
        self.assertEqual(audit["protocol"], "manifest_development")

    def test_missing_dev_holds_entire_wave_two_and_purges_adjacent_frames(self):
        splits, audit = original_split([
            record(100, "fit"), record(280, "fit"),
            record(300, "wave_2"), record(310, "wave_2"),
            record(800, "independent", "test"),
        ])
        self.assertEqual(audit["development_frames"], [300, 310])
        self.assertEqual(audit["training_frames"], [100])
        self.assertIn(280, audit["training_rows_removed_by_holdout_or_guard"])
        self.assertFalse(audit["v1_v3_split_equivalence_verified"])

    def test_does_not_promote_a_group_near_test_or_use_test_as_dev(self):
        _, audit = original_split([
            record(100, "fit"), record(300, "another"),
            record(600, "wave_2"), record(610, "independent", "test"),
        ])
        self.assertEqual(audit["protocol"], "v4_latest_eligible_group")
        self.assertEqual(audit["development_frames"], [300])
        self.assertEqual(audit["training_frames"], [100])

    def test_insufficient_groups_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "No disjoint original group"):
            original_split([record(100, "fit"), record(180, "fit"), record(500, "locked", "test")])


if __name__=="__main__":
    unittest.main()
