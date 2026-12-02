"""Frame-wise arm geometry for MediaPipe coordinates with a y-up world axis."""

import json
import numpy as np

SIDES = {"left": (11, 13, 15), "right": (12, 14, 16)}
EPSILON = 1e-6
MIN_VISIBILITY = .5


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def divide(vector, length):
    result = np.full_like(vector, np.nan, dtype=float)
    return np.divide(vector, length[..., None], out=result, where=length[..., None] > EPSILON)


def measured(values, valid):
    expanded = valid.reshape(valid.shape + (1,) * (values.ndim - valid.ndim))
    return np.where(expanded, values, np.nan)


def pose_valid(pose, visibility=MIN_VISIBILITY):
    return np.isfinite(pose).all(axis=-1) & (pose[..., 3] >= visibility)


def triplet(points):
    """Shared V4 cosine convention: vectors point from the elbow to S and W."""
    s, e, w = np.moveaxis(points, 1, 0)
    upper, forearm = e - s, w - e
    a, b = norm(upper), norm(forearm)
    valid = np.isfinite(points).all(axis=(1, 2)) & (a > EPSILON) & (b > EPSILON)
    upper_unit, fore_unit = divide(upper, a), divide(forearm, b)
    cosine = np.clip(np.sum(-upper_unit * fore_unit, axis=-1), -1, 1)
    reach = norm(w - s)
    ratio = np.divide(reach, a + b, out=np.full_like(a, np.nan), where=valid)
    return valid, upper, forearm, upper_unit, fore_unit, cosine, reach, np.clip(ratio, 0, 1), a + b


def velocity(angle, seconds, source):
    out = np.full(angle.shape, np.nan)
    delta = np.diff(seconds)
    if not len(delta):
        return out
    typical = np.median(delta[np.isfinite(delta) & (delta > 0)]) if np.any(np.isfinite(delta) & (delta > 0)) else 0
    valid = (delta > 0) & (delta <= typical * 2 + EPSILON) & (source[1:] == source[:-1])
    np.divide(np.diff(angle), delta, out=out[1:], where=valid)
    return out


def analyze(world, plane, seconds, source):
    """Return independent limb, torso and image metrics. Plane input is in pixels."""
    if world.shape != plane.shape or world.shape[1:] != (33, 4) or len(seconds) != len(world) or len(source) != len(world):
        raise ValueError("Expected synchronized (frames, 33, 4) landmarks, timestamps and sources.")
    wp = np.asarray(world[..., :3], dtype=float)
    okay = pose_valid(world)
    okay2d = pose_valid(plane)
    shoulder_center = (wp[:, 11] + wp[:, 12]) / 2
    pelvis_center = (wp[:, 23] + wp[:, 24]) / 2
    shoulder_vector = wp[:, 12] - wp[:, 11]
    width = norm(shoulder_vector)
    right = divide(shoulder_vector, width)
    up = shoulder_center - pelvis_center
    up -= np.sum(up * right, axis=-1)[:, None] * right
    up = divide(up, norm(up))
    front = np.cross(right, up)
    basis = np.stack((right, up, front), axis=1)
    torso_ok = okay[:, [11, 12, 23, 24]].all(axis=1) & np.isfinite(basis).all(axis=(1, 2))

    def body(vector, usable):
        return measured(np.einsum("nij,nj->ni", basis, vector), usable)

    features = {}
    for side, joints in SIDES.items():
        valid, upper, forearm, u, f, cosine, reach, ratio, chain = triplet(wp[:, joints])
        valid &= okay[:, joints].all(axis=1)
        rel_ok = valid & torso_ok
        theta = measured(np.degrees(np.arccos(cosine)), valid)
        xyz = measured(wp[:, joints], okay[:, joints])
        ixy = measured(plane[:, joints, :2], okay2d[:, joints])
        valid2, _, _, _, _, cos2, reach2, ratio2, chain2 = triplet(ixy)
        shoulder_width_px = norm(plane[:, 12, :2] - plane[:, 11, :2])
        width2_ok = okay2d[:, [11, 12]].all(axis=1) & (shoulder_width_px > EPSILON)
        projected_width = np.where(width2_ok, shoulder_width_px, np.nan)
        relative_e = divide(wp[:, joints[1]] - shoulder_center, width)
        relative_w = divide(wp[:, joints[2]] - shoulder_center, width)
        elbow_body = body(relative_e, rel_ok)
        bend_normal = np.cross(u, f)
        bend_normal = divide(bend_normal, norm(bend_normal))
        features[side] = {
            "elbow_angle_deg": theta,
            "elbow_cosine": measured(cosine, valid),
            "elbow_velocity_deg_s": velocity(theta, seconds, source),
            "extension_ratio": measured(ratio, valid),
            "shoulder_wrist_m": measured(reach, valid),
            "chain_length_m": measured(chain, valid),
            "upper_vector_m": measured(upper, valid),
            "forearm_vector_m": measured(forearm, valid),
            "upper_unit_body": body(u, rel_ok),
            "forearm_unit_body": body(f, rel_ok),
            "bend_normal_body": body(bend_normal, rel_ok),
            "elbow_body_sw": elbow_body,
            "wrist_body_sw": body(relative_w, rel_ok),
            "elbow_axis_distance_sw": norm(elbow_body[:, [0, 2]]),
            "xyz_m": xyz,
            "image_xy_px": ixy,
            "angle_2d_deg": measured(np.degrees(np.arccos(cos2)), valid2),
            "extension_2d_ratio": measured(ratio2, valid2),
            "projected_reach_sw": measured(reach2 / projected_width, valid2),
            "projected_chain_sw": measured(chain2 / projected_width, valid2),
            "visibility": world[:, joints, 3],
            "image_visibility": plane[:, joints, 3],
            "arm_valid": valid,
            "torso_valid": rel_ok,
            "image_valid": valid2,
        }
    return features


def from_labeler(data, width, height, fps):
    plane = data[:, 0].copy()
    plane[:, :, 0] *= width
    plane[:, :, 1] *= height
    seconds = np.arange(len(data)) / fps
    source = np.isfinite(plane[:, 11, 0])
    return analyze(data[:, 1], plane, seconds, source)


def json_numeric(array):
    if array.dtype == np.bool_:
        return array.tolist()
    safe = array.astype(object)
    safe[~np.isfinite(array)] = None
    return safe.tolist()


def rows_for_export(features, seconds):
    table = {side: {name: json_numeric(values) for name, values in block.items()} for side, block in features.items()}
    for i, time in enumerate(seconds):
        row = {"frame": i, "time_s": float(time)}
        for side, values in table.items():
            for key, series in values.items():
                value = series[i]
                row[f"{side}_{key}"] = json.dumps(value) if isinstance(value, list) else value
        yield row
