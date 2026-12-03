"""2. Apply the course height correction and compare upper-body processing methods."""
import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np

SHOULDERS = [11, 12]


def course_height_adjustment(course, raw):
    # Load the instructor's function exactly as written, independently of the Viser server.
    path = course / "scripts/p1_2_post_processing.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "create_height_corrected_target"]
    if len(functions) != 1:
        raise ValueError(f"Expected the instructor's height adjustment function in {path}")
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace[functions[0].name](raw)


def smooth(points, frames, usable, window, method="mean"):
    """Smooth only visible spans; coherence keeps movement in a sustained direction."""
    if method not in ("mean", "quadratic", "coherence") or window < 3 or window % 2 != 1:
        raise ValueError("Use mean, quadratic or coherence with an odd window of at least three.")
    result = points.copy()
    weights = {}
    for joint in range(points.shape[1]):
        selected = np.flatnonzero(usable[:, joint] & np.isfinite(points[:, joint]).all(axis=1))
        for span in np.split(selected, np.flatnonzero(np.diff(frames[selected]) != 1) + 1):
            width = min(window, len(span) if len(span) % 2 else len(span) - 1)
            if width >= 3:
                windows = np.lib.stride_tricks.sliding_window_view(points[span, joint], width, axis=0)
                half = width // 2
                if method == "mean":
                    fitted = windows.mean(axis=-1)
                elif method == "coherence":
                    path = np.linalg.norm(np.diff(windows, axis=-1), axis=1).sum(axis=-1)
                    straight = np.linalg.norm(windows[:, :, -1] - windows[:, :, 0], axis=1)
                    ratio = np.divide(straight, path, out=np.zeros_like(path), where=path > 1e-12)
                    average = windows.mean(axis=-1)
                    fitted = average + np.clip(ratio, 0, 1)[:, None] * (windows[:, :, half] - average)
                else:
                    if width not in weights:
                        x = np.arange(-half, half + 1, dtype=float)
                        design = np.column_stack([np.ones(width), x, x**2])
                        weights[width] = np.linalg.pinv(design)[0]
                    fitted = windows @ weights[width]
                result[span[half:-half], joint] = fitted
    return result


def conditions(course, frames, raw, visibility, threshold, window):
    usable = (visibility >= threshold) & np.isfinite(raw).all(axis=2)
    center = raw[:, SHOULDERS].mean(axis=1)
    valid = usable[:, SHOULDERS].all(axis=1)
    width = np.linalg.norm(raw[:, 11] - raw[:, 12], axis=1)
    valid &= np.isfinite(width) & (width > 1e-8)
    if not valid.any():
        raise ValueError("No frame has two reliable shoulder landmarks for normalization.")
    scale = float(np.median(width[valid]))
    height = course_height_adjustment(course, raw)
    centered = (raw - center[:, None, :]) / scale
    centered[~valid] = np.nan
    return {"A": raw, "B": height, "C": smooth(height, frames, usable, window),
            "D": centered, "E": smooth(centered, frames, usable & valid[:, None], window)}, usable, scale


SQUARE_EDGES = ((1, 0), (0, 1), (-1, 0), (0, -1))
SQUARE_CORNERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
HEX_RING = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def hex_pixel_cells(px, py, pitch):
    # Equal theoretical area: spacing**2 * sqrt(3)/2 == pitch**2.
    spacing = pitch * np.sqrt(2 / np.sqrt(3))
    r = 2 * py / (np.sqrt(3) * spacing)
    q = px / spacing - r/2
    cube = np.stack([q, r, -q-r], axis=-1)
    rounded = np.rint(cube).astype(int)
    adjust = np.argmax(np.abs(rounded - cube), axis=-1)[..., None]
    correction = np.take_along_axis(rounded, adjust, axis=-1) - rounded.sum(axis=-1, keepdims=True)
    np.put_along_axis(rounded, adjust, correction, axis=-1)
    return rounded[..., :2]


class ImageCellGrid:
    """Assign pixel centres to cells, keeping the same interior targets for every kernel."""

    def __init__(self, width, height, geometry, phase, pitch=6, border=36):
        y, x = np.indices((height, width))
        self.interior = ((x >= border) & (x < width - border) &
                         (y >= border) & (y < height - border)).ravel()
        if not self.interior.any():
            raise ValueError("Image has no interior pixels for this experiment.")
        px, py = x + 0.5 - phase, y + 0.5 - phase
        if geometry == "square":
            coords = np.stack([np.floor(px / pitch + .5), np.floor(py / pitch + .5)], axis=-1)
        elif geometry == "hex":
            coords = hex_pixel_cells(px, py, pitch)
        else:
            raise ValueError(f"Unsupported image grid: {geometry}")
        self.geometry = geometry
        self.cells, flat_ids, self.count = np.unique(coords.astype(int).reshape(-1, 2), axis=0,
                                                      return_inverse=True, return_counts=True)
        self.ids = flat_ids.ravel()
        self.lookup = {tuple(cell): i for i, cell in enumerate(self.cells)}
        self.target_ids = self.ids[self.interior]
        counts = np.bincount(self.target_ids, minlength=len(self.cells))
        self.active = np.flatnonzero(counts)
        self.target_counts = counts[self.active]
        self.near = self.neighbours(HEX_RING if geometry == "hex" else SQUARE_EDGES)
        if geometry == "square":
            self.diagonals = self.neighbours(SQUARE_CORNERS)
        else:
            self.coarse = self.parent_neighbours()

    def neighbours(self, offsets):
        return np.array([[self.lookup[tuple(cell + offset)] for offset in offsets]
                         for cell in self.cells[self.active]])

    def parent_neighbours(self):
        # An index-seven sublattice has bases (2,1), (-1,3). Each fine cell
        # belongs to exactly one parent, via one of the seven residue classes.
        children = np.array(((0, 0), *HEX_RING))
        by_class = {(q - 2*r) % 7: (q, r) for q, r in children}
        cells = self.cells[self.active]
        parent = cells - np.array([by_class[(q-2*r) % 7] for q, r in cells])
        steps = np.asarray(HEX_RING) @ np.array([[2, 1], [-1, 3]])
        adjacent_children = parent[:, None, None, :] + steps[None, :, None, :] + children
        ids = np.array([self.lookup[tuple(cell)] for cell in adjacent_children.reshape(-1, 2)])
        ids = ids.reshape(len(cells), 6, 7)
        if np.any(ids == self.active[:, None, None]):
            raise ValueError("A held-out cell occurs in the coarse features.")
        return ids

    @staticmethod
    def edge_feature(left, right):
        # Opposite cells of similar intensity provide a local directional cue.
        # Fixed scale of 12 grey levels; the final shared coefficient is fitted.
        weight = 1 / (12 / 255 + np.abs(left-right))
        return (weight * (left+right) * .5).sum(axis=1) / weight.sum(axis=1)

    def features(self, means):
        sides = means[self.near]
        half = sides.shape[1] // 2
        edge = self.edge_feature(sides[:, :half], sides[:, half:])
        if self.geometry == "hex":
            pooled = means[self.coarse].mean(axis=(1, 2))
            return {"hex6_tied": sides.mean(axis=1, keepdims=True), "hex6": sides,
                    "hex6_pool7": np.column_stack([sides, pooled]),
                    "hex6_edge": np.column_stack([sides, edge]),
                    "hex6_pool7_edge": np.column_stack([sides, pooled, edge])}
        corners = means[self.diagonals]
        edge8 = self.edge_feature(np.column_stack([sides[:, :2], corners[:, :2]]),
                                  np.column_stack([sides[:, 2:], corners[:, 2:]]))
        return {"square4_tied": sides.mean(axis=1, keepdims=True), "square4": sides,
                "square8": np.column_stack([sides, corners]), "square4_edge": np.column_stack([sides, edge]),
                "square8_edge": np.column_stack([sides, corners, edge8])}

    def frame_statistics(self, grey, previous):
        # [X, 1, y]'[X, 1, y] is sufficient to fit a shared kernel and bias.
        pixels = grey.ravel().astype(float) / 255
        means = np.bincount(self.ids, weights=pixels) / self.count
        labels = pixels[self.interior]
        sums = np.bincount(self.target_ids, weights=labels, minlength=len(means))[self.active]
        changed = np.zeros(labels.size, dtype=bool) if previous is None else (
            np.abs(labels - previous.ravel()[self.interior].astype(float)/255) > 20.0/255 + 1e-12)
        counts_changed = np.bincount(self.target_ids[changed], minlength=len(means))[self.active]
        changed_sums = np.bincount(self.target_ids[changed], weights=labels[changed], minlength=len(means))[self.active]
        moments = {}
        for name, values in self.features(means).items():
            design = np.column_stack([values, np.ones(len(values))])
            for suffix, counts, total, target in [("", self.target_counts, sums, labels),
                                                  ("_changed", counts_changed, changed_sums, labels[changed])]:
                gram = np.empty((design.shape[1] + 1, design.shape[1] + 1))
                gram[:-1, :-1] = design.T @ (design * counts[:, None])
                gram[-1, :-1] = gram[:-1, -1] = design.T @ total
                gram[-1, -1] = target @ target
                moments[name + suffix] = gram
        return moments


AUDIT_FILTERS = {"MA5": "mean", "SG5": "quadratic", "Coherence5": "coherence"}


def measured_arm_ranges(out, frames, raw, centered, usable, scale):
    """Use the same observed wrist and timestamps in every paired comparison."""
    from access_dance_03_compare import arm_intervals

    labels_path = out.parent / "reviewed_segments.csv"
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        labels = {r["clip_id"]: r for r in csv.DictReader(stream)}
    relative_cm = (raw - raw[:, SHOULDERS].mean(axis=1)[:, None]) * 100
    selections = arm_intervals(labels_path, frames, usable, relative_cm)
    trajectories = {}
    for name, mode in AUDIT_FILTERS.items():
        processed = smooth(centered, frames, usable, 5, mode)
        trajectories[name] = ((processed[:, :, 1] - processed[:, SHOULDERS, 1].mean(axis=1)[:, None])
                              * (100 * scale))
    records = []
    for clip_id, wrist, indices, extent in selections:
        label = labels[clip_id]
        start, stop = int(label["clip_start_frame_inclusive"]), int(label["clip_end_frame_exclusive"])
        inside = (frames >= start) & (frames < stop)
        coverage = {str(w): int((inside & usable[:, [*SHOULDERS, w]].all(axis=1)).sum()) for w in (15, 16)}
        row = dict(clip_id=clip_id, label=label["manual_label"], annotated_frames=stop-start,
                   recording_start_s=float(label["recording_start_s"]), valid_frames_by_wrist=coverage,
                   selected_wrist=wrist, raw_range_cm=extent, methods={})
        if wrist is not None:
            for name, y in trajectories.items():
                filtered = float(np.ptp(y[indices, wrist]))
                row["methods"][name] = dict(range_cm=filtered, signed_difference_cm=filtered-extent)
        records.append(row)
    groups = {}
    for label in ("Arm Raise", "Arm Lower"):
        labelled = [r for r in records if r["label"] == label]
        chosen = [r for r in labelled if r["selected_wrist"] is not None]
        methods = {}
        for name in AUDIT_FILTERS:
            diffs = [r["methods"][name]["signed_difference_cm"] for r in chosen]
            methods[name] = dict(median_signed_cm=float(np.median(diffs)) if diffs else None,
                                 median_absolute_cm=float(np.median(np.abs(diffs))) if diffs else None)
        groups[label] = dict(evaluated=len(chosen), annotated=len(labelled), methods=methods)
    return records, groups


def central_spike_test(frames, visibility, centered, scale):
    """Compare paired perturbations against an observed reference, in shoulder widths."""
    candidates = np.arange(0, len(frames)-4, 5)[:, None] + np.arange(5)
    valid = (visibility[:, [*SHOULDERS, 16]] >= .8).all(axis=1) & np.isfinite(centered[:, 16]).all(axis=1)
    good = valid[candidates].all(axis=1) & (np.diff(frames[candidates], axis=1) == 1).all(axis=1)
    windows = candidates[good]
    summary = dict(visibility_min=.8, wrist=16, nonoverlap_windows=len(windows), method_results=[])
    if not len(windows):
        return summary
    observed = centered[windows, 16]
    target = observed[:, 2, :]
    directions = np.vstack((np.eye(3), -np.eye(3)))
    for amplitude in (0., .1, .3):
        axes = directions if amplitude else directions[:1]
        inputs = np.repeat(observed[:, None], len(axes), axis=1)
        inputs[:, :, 2] += amplitude * axes
        # Each independent window/direction is a track with exactly five frames.
        tracks = inputs.reshape(-1, 5, 3).transpose(1, 0, 2)
        available = np.ones(tracks.shape[:2], dtype=bool)
        base_cm = amplitude * scale * 100
        for name, mode in AUDIT_FILTERS.items():
            estimates = smooth(tracks, np.arange(5), available, 5, mode)[2].reshape(len(windows), len(axes), 3)
            distances_cm = np.linalg.norm(estimates - target[:, None, :], axis=2) * (100*scale)
            errors = np.sqrt(np.mean(distances_cm**2, axis=1))
            summary["method_results"].append(dict(method=name, displacement_shoulder_widths=amplitude,
                unfiltered_error_cm=base_cm, median_window_rmse_cm=float(np.median(errors)),
                p90_window_rmse_cm=float(np.percentile(errors,90)), windows_below_unfiltered=int((errors < base_cm).sum())))
    return summary


def audit_smoothing(out):
    from access_dance_01_extract import read_raw
    frames, raw, visibility = read_raw(out / "raw_keypoints.npz")
    with np.load(out / "comparison.npz", allow_pickle=False) as data:
        if not np.array_equal(data["frame"], frames) or not np.array_equal(data["A"], raw, equal_nan=True):
            raise ValueError("Raw and comparison data do not match.")
        if not np.array_equal(data["visibility"], visibility, equal_nan=True):
            raise ValueError("Visibility mismatch.")
        threshold, centered = float(data["visibility_threshold"]), data["D"]
        scale = float(data["shoulder_scale_m"])
    vis_ok = np.isfinite(raw).all(axis=2) & (visibility >= threshold)
    shoulder_width = np.linalg.norm(raw[:, 11] - raw[:, 12], axis=1)
    valid = vis_ok[:, SHOULDERS].all(axis=1) & (shoulder_width > 1e-8)
    widths = shoulder_width[valid]
    if not len(widths) or not np.isclose(np.median(widths), scale):
        raise ValueError("Saved scale does not match the valid shoulder-width median.")
    midpoint = raw[:, SHOULDERS].mean(axis=1)
    expected = (raw - midpoint[:, None]) / scale
    expected[~valid] = np.nan
    np.testing.assert_allclose(centered, expected, rtol=1e-6, atol=1e-6, equal_nan=True)
    usable = vis_ok & np.isfinite(centered).all(axis=2)
    records, groups = measured_arm_ranges(out, frames, raw, centered, usable, scale)
    normalization = dict(visibility_min=threshold, reliable_frames=int(len(widths)),
                        shoulder_width_p10_median_p90_cm=(100*np.percentile(widths,[10,50,90])).tolist(),
                        roundtrip_max_abs_cm=float(np.nanmax(np.abs(centered[valid]*scale + midpoint[valid,None] - raw[valid]))*100))
    spikes = central_spike_test(frames, visibility, centered, scale)
    result = dict(normalization=normalization, minimum_segment_coverage=.8,
                  arm_segments=records, grouped_ranges=groups, central_spike_test=spikes)
    output = out / "smoothing_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(f"Shoulder scale {100*scale:.2f} cm | {len(widths)} reliable frames")
    for name, group in groups.items():
        print(f"{name} {group['evaluated']}/{group['annotated']} clips | median absolute range differences (cm)")
        for method, values in group["methods"].items():
            error = values["median_absolute_cm"]
            print(f"  {method}: {error:.2f}" if error is not None else f"  {method}: unavailable")
    print(f"Known synthetic central spikes on measured right-wrist tracks: {spikes['nonoverlap_windows']} windows")
    for row in spikes["method_results"]:
        print(f"  {row['unfiltered_error_cm']:.2f} cm input | {row['method']} | "
              f"window RMSE median {row['median_window_rmse_cm']:.2f} cm")
    print(output.resolve())
    return result


def depth_candidates(out):
    """Test hidden wrist Z against its saved observation; XY is in the pose frame."""
    from access_dance_01_extract import read_raw
    frames, raw, visibility = read_raw(out / "raw_keypoints.npz")
    # Subtract the shoulder midpoint, without rescaling MediaPipe metres.
    points = raw - raw[:, SHOULDERS].mean(axis=1)[:, None, :]
    usable = (visibility >= .8) & np.isfinite(points).all(axis=2)
    span = int(frames[-1] - frames[0] + 1)
    train = frames < frames[0] + .60 * span
    test = frames >= frames[0] + .67 * span
    rows, calibration = [], {}
    names = ("previous", "temporal", "bone_nearest", "particle_relation")
    for side, elbow, wrist in (("left",13,15), ("right",14,16)):
        ok = usable[:, [11,12,elbow,wrist]].all(axis=1)
        lengths = np.linalg.norm(points[:,wrist] - points[:,elbow], axis=1)
        values = lengths[ok & train]
        centers = np.flatnonzero(ok[1:-1] & ok[:-2] & ok[2:] &
                                 (np.diff(frames)[:-1] == 1) & (np.diff(frames)[1:] == 1)) + 1
        fit = centers[train[centers+1]]
        if not len(values) or not len(fit):
            continue
        z = points[:,wrist,2]
        bone = float(np.median(values))
        # Use only calibration observations to choose both energy scales.
        sigma_b = max(.005, float(1.4826*np.median(np.abs(values-bone))))
        sigma_t = max(.005, float(1.4826*np.median(np.abs(z[fit]-(z[fit-1]+z[fit+1])*.5))))
        calibration[side] = dict(bone_m=bone, sigma_bone_m=sigma_b, sigma_temporal_m=sigma_t,
                                 fit_bones=int(values.size), fit_triplets=int(fit.size))
        last_frame = -np.inf
        for t in centers[test[centers-1]]:
            if frames[t] - last_frame < 3:
                continue
            last_frame = frames[t]
            # The centre wrist Z is hidden until scoring.  Both adjacent frames
            # are available only in offline processing.
            before, after = z[t-1], z[t+1]
            temporal = (before+after)/2
            radial = np.linalg.norm(points[t,wrist,:2]-points[t,elbow,:2])
            ez = points[t,elbow,2]
            feasible = bool(radial <= bone)
            roots = ez + np.array([-1.,1.])*np.sqrt(max(0.,bone**2-radial**2))
            inferred = roots[np.argmin(np.abs(roots-temporal))] if feasible else temporal
            hypotheses = np.array([temporal-sigma_t, temporal, temporal+sigma_t])
            if feasible:
                hypotheses = np.unique(np.r_[hypotheses, roots])
            residual = np.hypot(radial,hypotheses-ez)-bone
            energy = .5*((hypotheses-temporal)/sigma_t)**2 + .5*(residual/sigma_b)**2
            weights = np.exp(-(energy-energy.min()))
            weights /= weights.sum()
            estimate = dict(zip(names, map(float,(before,temporal,inferred,weights@hypotheses))))
            rows.append(dict(wrist=side, frame=int(frames[t]), feasible=feasible,
                             observed_z_m=float(z[t]), predicted_z_m=estimate,
                             hypotheses_m=hypotheses.tolist(), normalized_scores=weights.tolist()))
    if not rows:
        raise ValueError("No separated calibration/test observations meet the visibility rule.")
    metrics = {}
    for group in ("both","left","right"):
        group_rows = [r for r in rows if group == "both" or r["wrist"]==group]
        if not group_rows:
            continue
        measures = {}
        for name in names:
            err = np.array([r["predicted_z_m"][name]-r["observed_z_m"] for r in group_rows])*100
            measures[name] = dict(mae_cm=float(np.mean(np.abs(err))), rmse_cm=float(np.sqrt(np.mean(err**2))),
                                  p90_abs_cm=float(np.percentile(np.abs(err),90)))
        metrics[group] = dict(wrist_frames=len(group_rows), infeasible=sum(not r["feasible"] for r in group_rows),
                              methods=measures)
    result = dict(target="Artificially hidden MediaPipe shoulder-relative wrist Z in metres", visibility_min=.8,
                  fit_fraction=.60, test_from_fraction=.67, calibration=calibration, groups=metrics, windows=rows)
    (out/"depth_candidates.json").write_text(json.dumps(result,indent=2,allow_nan=False), encoding="utf-8")
    print(f"Hidden observed wrist Z: {len(rows)} wrist/frame observations; units: cm")
    for name,m in metrics["both"]["methods"].items():
        print(f"{name:20} MAE={m['mae_cm']:.3f}   RMSE={m['rmse_cm']:.3f}   P90={m['p90_abs_cm']:.3f}")
    print(out/"depth_candidates.json")


def check_hex_backward(out):
    """Synthetic operator check in a PyTorch environment, independent of OpenCV."""
    import torch
    class HexConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(7, dtype=torch.float64))
            self.bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

        def forward(self, cells, neighbours):
            # Dimension 0 indexes actual axial cells. Dimension 1 is centre + six neighbours.
            return (cells[neighbours] * self.weight).sum(dim=-1) + self.bias

    coords = [(q,r) for q in range(-5,6) for r in range(-5,6) if abs(q+r)<=5]
    ids = {qr:i for i,qr in enumerate(coords)}
    offsets = ((0,0), *HEX_RING)
    centres = [(q,r) for q,r in coords if all((q+dq,r+dr) in ids for dq,dr in offsets)]
    lookup = torch.tensor([[ids[q+dq,r+dr] for dq,dr in offsets] for q,r in centres])
    xy = np.array([(np.sqrt(3)*(q+r/2),1.5*r) for q,r in offsets[1:]])
    np.testing.assert_allclose(np.linalg.norm(xy,axis=1),np.sqrt(3))
    generator = torch.Generator().manual_seed(42)
    data = torch.randn(len(coords), dtype=torch.float64, generator=generator)
    true_kernel = torch.tensor([.25,-.15,.30,.07,-.09,.18,.05], dtype=torch.float64)
    target = data[lookup] @ true_kernel + .11
    layer = HexConv()
    optimizer = torch.optim.SGD(layer.parameters(), lr=.12)
    initial = float(torch.mean((layer(data,lookup)-target)**2).detach())
    for step in range(160):
        optimizer.zero_grad()
        loss = torch.mean((layer(data,lookup)-target)**2)
        loss.backward()
        if step==0:
            gradients = [*layer.weight.grad.tolist(),float(layer.bias.grad)]
        optimizer.step()
    final = float(torch.mean((layer(data,lookup)-target)**2).detach())
    assert final < initial*1e-7 and all(abs(v)>1e-10 for v in gradients)
    result = dict(input="synthetic axial lattice, one channel", seed=42, valid_centres=len(centres),
                  torch_version=str(torch.__version__), initial_mse=initial, final_mse=final,
                  first_gradients=gradients, fitted_weights=layer.weight.detach().tolist(), bias=float(layer.bias.detach()))
    (out/"hex_backward_check.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"Synthetic 7 weights + bias: {len(centres)} centres; MSE {initial:.6g} -> {final:.6g}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-smoothing", action="store_true",
                        help="Measure normalization, per-action motion ranges and known central position spikes")
    mode.add_argument("--depth-candidates", action="store_true", help="Hide observed wrist Z and score temporal and anatomical candidates")
    mode.add_argument("--hex-backward", action="store_true", help="Run a synthetic PyTorch axial-kernel gradient test")
    parser.add_argument("--visibility", type=float, default=0.5)
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args(argv)
    if args.depth_candidates:
        depth_candidates(args.run_dir)
        return
    if args.hex_backward:
        check_hex_backward(args.run_dir)
        return
    if args.audit_smoothing:
        audit_smoothing(args.run_dir)
        return
    if not 0 <= args.visibility <= 1 or args.window < 5 or args.window % 2 != 1:
        parser.error("Use visibility in [0, 1] and an odd smoothing window of at least 5.")
    info = json.loads((args.run_dir / "source.json").read_text(encoding="utf-8"))
    from access_dance_01_extract import read_raw, recorded_course
    frames, raw, vis = read_raw(args.run_dir / "raw_keypoints.npz")
    methods, usable, scale = conditions(recorded_course(info), frames, raw, vis, args.visibility, args.window)
    np.savez_compressed(args.run_dir / "comparison.npz", frame=frames, **methods,
                        visibility=vis, usable=usable, shoulder_scale_m=scale, fps=info["fps"],
                        visibility_threshold=args.visibility, smoothing_window=args.window,
                        smoothing_method="centered moving average, original span edges")


if __name__ == "__main__":
    main()
