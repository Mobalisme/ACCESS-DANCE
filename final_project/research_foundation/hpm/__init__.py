"""HPM: reusable image, space and relation operators developed in ACCESS DANCE Track B.
See README.md for which operators are existing methods and which are ours, and the evidence for each."""
from .ops import TapConv, DiffOp, SampledOp, neighbours, SQ9, SQ7, HEX7, HEX_UNIT7, SQ9_F, SQ7_F
from .relation import HPMRel
from .evidence import path_evidence, Grid
from .selection import tree_dp, TREE
