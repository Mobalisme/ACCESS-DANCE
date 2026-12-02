import csv

SIZE = 128
HEAT = 32
JOINTS = [f'{side}_{joint}' for joint in ('shoulder','elbow','wrist','hip') for side in ('left','right')]


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))
