# HPM — image, space and relation operators from ACCESS DANCE (Track B)

Each operator is a standalone PyTorch module; nothing here depends on ACCESS DANCE data.
"Origin" keeps existing methods apart from ours.  Evidence = the experiment that tested it
(`research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md`).

| Module | Operator | Origin | Status / evidence |
|---|---|---|---|
| `ops.TapConv` | conv as explicit taps (square 9/7, hex 7) | existing (conv, HexaConv) | baseline; hex lattice gave no gain (E-V1, E-V3) |
| `ops.DiffOp` | centre + gated neighbour differences at fixed taps | ours | no gain at fixed taps (E-V1 D/E) |
| `ops.SampledOp(mode="free")` | learned per-site tap offsets | existing (Deformable Conv v1) | large gain; ~40% of it explained by wider reach (E-V6) |
| `ops.SampledOp(mode="affine")` | tap pattern moved as a whole by a per-site 2x2 matrix ("Dynamic Hexagonal", DH) | ours (check literature for affine-constrained deformable kernels) | fewer parameters/FLOPs, but NOT faster or smaller in memory so far (E-V8); not "lightweight" until measured |
| `ops.SampledOp(diff=True)` | adaptive positions + gated differences (FD / DHD) | ours | best candidate generation in every comparison so far (E-V2..V7) |
| `relation.HPMRel` | gated geometric joint-pair relations over time | ours (relative of Relation Networks) | 7-class actions 96.0% vs 66.7% raw MLP; robust to tempo, mirror (E-B2..B4) |
| `evidence.path_evidence` | support E / contradiction R along a proposed connection | ours (relative of OpenPose PAF, but unsupervised) | no independent gain; "contradiction" sign wrong on learned features (E-V9) |
| `evidence.cross_section` | feature profiles ACROSS a proposed connection at several offsets (coherence, sideways contrast, symmetry, edge) | ours (idea relates to active shape model profiles / ridge filters) | under test (E-V12) |
| `ops.SampledOp(gate="none"/"magdir")`, `mode="rot"/"scale"/"rotscale"`, bases `CIRCLE9`, `TRI4` | ablations of FD and DH | ours (ablations) | under test (E-V11) |
| `selection.tree_dp` | exact max-sum over a body tree | existing (pictorial structures) | inference used by E-V9 |

Not yet implemented (designed in EXPERIMENTS E-V4): particle assembly (attraction / repulsion), body-part
structure formation, temporal comparison.

## Sampling implementation (E-V10)
`SampledOp` now samples all K taps with one `grid_sample` on a (B, K*H, W) grid instead of copying the
feature map K times.  `python -m hpm.tests_sampling [--device cuda]` checks it against the old path with
tolerances fixed in advance (forward <= 1e-5, gradient <= 1e-4) and times both after warm-up with
synchronisation.  CPU check (cloud, batch 8): forward identical, gradients within 1.4e-6, all pass.
Old checkpoints load unchanged (same parameter names).

## Planned modules (not implemented yet)
`hpm.particle` (Adaptive Particle Field, attraction/repulsion), `hpm.structure`, `hpm.motion`,
packaging (`pyproject.toml`), NumPy-only non-learned algorithms separated from PyTorch modules.
