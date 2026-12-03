from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / "hpm_field_v2"
V1 = ROOT.parent / "hpm_field"
PROJECT = ROOT.parents[1]
sys.path[:0] = [str(V2), str(V1)]
from common import setup, save_csv, write_json, read_csv
