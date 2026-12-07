import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from actions import coverage
from pose_data import NAMES,emit,parse_annotations


def coco_fixture():
    points=[]
    for i,name in enumerate(NAMES):
        points.extend((i+1,i+2,1 if name=="right_elbow" else 0 if name=="left_wrist" else 2))
    return {"categories":[{"id":1,"name":"person","keypoints":list(NAMES)}],
            "images":[{"id":10,"file_name":"000000000010.jpg"}],
            "annotations":[{"id":3,"image_id":10,"category_id":1,"bbox":[0,0,80,90],"keypoints":points}]}


class DatasetTests(unittest.TestCase):
    def test_writes_all_joints_and_keeps_missing_and_occluded_distinct(self):
        with TemporaryDirectory() as directory:
            out=Path(directory)
            placeholder=out/"fixture.jpg"
            placeholder.touch()
            emit(coco_fixture(),"coco2017","val2017","test",out,lambda _:placeholder,1,"fixture")
            with (out/"joints.csv").open(newline="",encoding="utf8") as file:
                rows={row["joint"]:row for row in csv.DictReader(file)}
            self.assertEqual(len(rows),17)
            self.assertEqual(rows["right_elbow"]["visibility"],"occluded")
            self.assertEqual(rows["left_wrist"]["x_px"],"")
            self.assertEqual(rows["right_elbow"]["scale_px"],"90.0")
            self.assertEqual(rows["right_elbow"]["reference_source"],"human")

    def test_unknown_dataset_joint_order_is_not_guessed(self):
        doc=coco_fixture()
        doc["categories"][0]["keypoints"][5]="ambiguous shoulder"
        with self.assertRaisesRegex(ValueError,"unambiguously"):
            parse_annotations(doc)

    def test_overlapping_action_windows_are_not_independent_examples(self):
        common=dict(label="Clap",reference_source="human",split="train",recording="a",person="")
        items=[dict(common,start_s=0,end_s=2),dict(common,start_s=1,end_s=3),
               dict(common,start_s=4,end_s=5),dict(common,split="test",start_s=8,end_s=9)]
        result=coverage(items,["Clap"])["Clap"]["human"]
        self.assertEqual(result["merged_train_intervals"],2)
        self.assertEqual(result["independent_recordings"],1)
        self.assertEqual(result["confirmed_person_ids"],0)


if __name__=="__main__":
    unittest.main()
