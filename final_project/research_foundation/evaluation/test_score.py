import unittest
from score import score_actions, score_pose


class CommonMetricsTests(unittest.TestCase):
    def pose_row(self,frame,source="human",split="test",group="person1"):
        return dict(recording="video", person="person1", frame=str(frame), joint="left_wrist",
                    x_px="10", y_px="20", scale_px="20", visibility="occluded",
                    reference_source=source, split=split, split_group=group)

    def test_missing_predictions_count_against_pck_and_pseudo_is_excluded(self):
        references=[self.pose_row(1),self.pose_row(2),self.pose_row(3,source="pseudo")]
        trial=[dict(references[0],x_px="11")]
        result=score_pose(references,trial,"test","human")["overall"]
        self.assertEqual(result["reference_count"],2)
        self.assertEqual(result["coverage"],.5)
        self.assertEqual(result["mean_normalized_error"],.05)
        self.assertEqual(result["pck_at_005"],.5)

    def test_refuses_participant_leakage(self):
        with self.assertRaisesRegex(ValueError,"crosses data splits"):
            score_pose([self.pose_row(1),self.pose_row(2,split="dev")],[],"test","human")

    def test_action_paired_window_and_macro_f1(self):
        labels=["Arm Cross","Clap"]+[f"test fixture label {i}" for i in range(28)]
        truth=[dict(recording="video",person="p",segment_id=str(i),start_s=str(i),end_s=str(i+1),
                    label=label,split="test",split_group="p",reference_source="human")
               for i,label in enumerate(labels[:2])]
        result=score_actions(truth,[truth[0]],labels,"test","human")
        self.assertEqual(result["accuracy"],.5)
        self.assertEqual(result["macro_f1"],.5)
        self.assertEqual(result["classes"]["Clap"]["recall"],0.)
        with self.assertRaisesRegex(ValueError,"same real-time window"):
            score_actions(truth,[dict(truth[0],end_s="2")],labels,"test","human")


if __name__=="__main__":
    unittest.main()
