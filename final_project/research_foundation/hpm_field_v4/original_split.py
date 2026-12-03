"""Resolve the original recording's split before reading any images or targets."""
from collections import Counter


TRAIN_ROLES = {"train", "training"}
DEV_ROLES = {
    "dev", "development", "val", "valid", "validation", "dev_val",
    "dev_validation", "development_validation", "dev_holdout",
}
GUARD_FRAMES = 30  # About one second in the original 29.692 FPS recording.


def original_split(records):
    roles = Counter(str(row.get("split", "")).strip() for row in records)
    train, dev, protected = [], [], []
    for row in records:
        role = str(row.get("split", "")).strip().lower().replace("-", "_").replace(" ", "_")
        if role in TRAIN_ROLES:
            train.append(row)
        elif role in DEV_ROLES:
            dev.append(row)
        else:
            protected.append(row)

    def frame(row):
        return int(row["frame"])

    def group(row):
        value = row.get("group")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Original frame {frame(row)} is missing its choreography group")
        return value

    def near(frame_number, candidates):
        return any(abs(frame_number - other) <= GUARD_FRAMES for other in candidates)

    if not train:
        raise ValueError(f"No original training rows in manifest. Split names and counts: {dict(roles)}")
    protected_frames = {frame(row) for row in protected}
    protected_groups = {row.get("group") for row in protected}
    protocol = "manifest_development"
    if not dev:
        blocks = {}
        for row in train:
            blocks.setdefault(group(row), []).append(row)
        allowed = [
            name for name, rows in blocks.items()
            if name not in protected_groups
            and all(not near(frame(row), protected_frames) for row in rows)
            and any(
                group(row) != name
                and group(row) not in protected_groups
                and not near(frame(row), {frame(candidate) for candidate in rows} | protected_frames)
                for row in train
            )
        ]
        if not allowed:
            raise ValueError(f"No disjoint original group for V4 development. Manifest splits: {dict(roles)}")
        # V2 excluded wave_2 from its additional training frame extraction.
        # The fallback defines a V4 protocol, without inferring V1–V3 validation membership.
        chosen = "wave_2" if "wave_2" in allowed else max(
            allowed, key=lambda name: (max(map(frame, blocks[name])), name)
        )
        dev = blocks[chosen]
        protocol = "v4_wave_2_holdout" if chosen == "wave_2" else "v4_latest_eligible_group"

    dev_frames = {frame(row) for row in dev}
    dev_groups = {group(row) for row in dev}
    if (len(dev_frames) != len(dev) or dev_groups & protected_groups
            or any(near(number, protected_frames) for number in dev_frames)):
        raise ValueError("Original development duplicates frames or conflicts with reserved groups/frames")
    removed = []
    fit = []
    forbidden = dev_frames | protected_frames
    for row in train:
        number = frame(row)
        if group(row) in dev_groups or group(row) in protected_groups or near(number, forbidden):
            removed.append(number)
        else:
            fit.append(row)
    if not fit or len({frame(row) for row in fit}) != len(fit):
        raise ValueError(f"Original training is empty or duplicated after the split guard: {dict(roles)}")
    metadata = {
        "protocol": protocol,
        "manifest_split_counts": dict(roles),
        "development_groups": sorted(dev_groups),
        "development_frames": sorted(dev_frames),
        "training_frames": sorted(frame(row) for row in fit),
        "training_rows_removed_by_holdout_or_guard": sorted(set(removed)),
        "protected_rows_excluded": len(protected),
        "guard_frames": GUARD_FRAMES,
        "v1_v3_split_equivalence_verified": False,
    }
    return {"train": fit, "dev": dev}, metadata
