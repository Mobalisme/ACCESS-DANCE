# HPM — image, space and relation operators from ACCESS DANCE (Track B)

Each operator is a standalone PyTorch module; nothing here depends on ACCESS DANCE data.
"Origin" keeps existing methods apart from ours.  Evidence = the experiment that tested it
(`research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md`).

| Module | Operator | Origin | Status / evidence |
|---|---|---|---|
| `ops.TapConv` | conv as explicit taps (square 9/7, hex 7) | existing (conv, HexaConv) | baseline; hex lattice gave no gain (E-V1, E-V3) |
| `ops.DiffOp` | centre + gated neighbour differences at fixed taps | ours | no gain at fixed taps (E-V1 D/E) |
| `ops.SampledOp(mode="free")` | learned per-site tap offsets | existing (Deformable Conv v1) | large gain; ~40% of it explained by wider reach (E-V6) |
| `ops.SampledOp(mode="affine")` | tap pattern moved as a whole by a per-site 2x2 matrix ("Dynamic Hexagonal", DH) | ours (check literature for affine-constrained deformable kernels) | most parameter-efficient (E-V3) |
| `ops.SampledOp(diff=True)` | adaptive positions + gated differences (FD / DHD) | ours | best candidate generation in every comparison so far (E-V2..V7) |
| `relation.HPMRel` | gated geometric joint-pair relations over time | ours (relative of Relation Networks) | 7-class actions 96.0% vs 66.7% raw MLP; robust to tempo, mirror (E-B2..B4) |
| `evidence.path_evidence` | support E / contradiction R along a proposed connection | ours (relative of OpenPose PAF, but unsupervised) | under test (E-V9) |
| `selection.tree_dp` | exact max-sum over a body tree | existing (pictorial structures) | inference used by E-V9 |

Not yet implemented (designed in EXPERIMENTS E-V4): particle assembly (attraction / repulsion), body-part
structure formation, temporal comparison.
