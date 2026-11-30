"""Compare compact movement descriptors on the frozen ACCESS DANCE segment split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def describe(poses, style):
    # Joint order: nose, shoulders, elbows, wrists, hips. Last channel is validity.
    xyz = poses[:, :, :3].astype(float)
    xyz[poses[:, :, 7] == 0] = np.nan
    arms = []
    for shoulder, elbow, wrist, mirror in [(1, 3, 5, 1), (2, 4, 6, -1)]:
        arm = xyz[:, [elbow, wrist]] - xyz[:, [shoulder]]
        arm[:, :, 0] *= mirror
        arms.append(arm.reshape(len(arm), 6))
    # Use the more mobile arm first. Rank using observed joint pairs only.
    def mobility(arm):
        ranges = [np.ptp(column[np.isfinite(column)]) for column in arm.T
                  if np.isfinite(column).sum() >= 3]
        return max(ranges, default=0)
    arms.sort(key=mobility, reverse=True)
    torso = (xyz[:, 1] + xyz[:, 2] - xyz[:, 7] - xyz[:, 8]) / 2
    torso[:, 0] = np.abs(torso[:, 0])
    channels = np.column_stack([*arms, torso])
    values = []
    time = np.linspace(0, 1, len(poses))
    for column in channels.T:
        good = np.isfinite(column)
        if good.sum() < 3:
            values.extend([np.nan] * (3 if style == 'trajectory' else 2))
            continue
        times, coords = time[good], column[good]
        if style == 'trajectory':
            # Sample only within observed coverage, never extrapolate hidden endpoints.
            values.extend(np.interp([0.15, 0.5, 0.85], times, coords,
                                    left=np.nan, right=np.nan))
        else:
            early, late = coords[times <= 0.35], coords[times >= 0.65]
            change = np.median(late) - np.median(early) if len(early) and len(late) else np.nan
            values.extend([np.median(coords), change])
    return np.array(values)


def predict(x, y, sample, method):
    # All imputation, scaling and fitting are local to this training fold.
    keep = np.isfinite(x).sum(axis=0) >= 2
    x = x[:, keep]
    center = np.nanmedian(x, axis=0)
    scale = np.maximum(np.nanstd(x, axis=0), 0.15)
    x = np.nan_to_num((x - center) / scale)
    sample = np.nan_to_num((sample[keep] - center) / scale)
    classes = np.unique(y)
    if method == 'ridge':
        target = (y[:, None] == classes).astype(float)
        # Class-balanced ridge with a free intercept, unit regularization.
        weights = np.array([1 / sum(y == label) for label in y])
        mean = np.average(x, axis=0, weights=weights)
        prior = np.average(target, axis=0, weights=weights)
        design = x - mean
        coeff = np.linalg.solve(design.T @ (weights[:, None] * design) + np.eye(x.shape[1]),
                                design.T @ (weights[:, None] * (target - prior)))
        return int(classes[np.argmax((sample - mean) @ coeff + prior)])
    if method == 'centroid':
        prototypes = np.array([x[y == label].mean(axis=0) for label in classes])
        return int(classes[np.argmin(np.linalg.norm(prototypes - sample, axis=1))])
    return int(y[np.argmin(np.linalg.norm(x - sample, axis=1))])


def scores(actual, preds, n):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (actual, preds), 1)
    counts = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * cm.diagonal(), counts, out=np.zeros(n), where=counts > 0)
    return dict(correct=int(np.trace(cm)), total=len(actual), accuracy=float(np.mean(actual == preds)),
                macro_f1=float(f1.mean()), confusion_true_rows=cm.tolist())


def run(folder, out):
    path = folder / 'dataset.npz'
    manifest = json.loads((folder / 'dataset.json').read_text(encoding='utf-8-sig'))
    names = manifest['classes']
    assert manifest['feature_config']['joints'] == [0,11,12,13,14,15,16,23,24]
    with np.load(path, allow_pickle=False) as data:
        y, split, ids = (data[k] for k in ('labels','split','clip_ids'))
        tracks = [row[:length].reshape(-1, 9, 8) for row, length in zip(data['features'],data['lengths'])]
    assert [(s['clip_id'],s['split'],s['label_id']) for s in manifest['segments']] == list(zip(ids,split,y))
    train, val = np.flatnonzero(split == 'train'), np.flatnonzero(split == 'validation')
    candidates = []
    descriptors = {}
    for style in ['motion_summary', 'trajectory']:
        x = np.array([describe(track, style) for track in tracks])
        descriptors[style] = x
        for method in ['centroid', 'nearest', 'ridge']:
            predictions = []
            for i in train:
                fit = train[train != i]
                predictions.append(predict(x[fit], y[fit], x[i], method))
            candidates.append(dict(style=style, method=method, **scores(y[train],predictions,len(names))))
    # Tie order is fixed by enumeration. Validation labels never select a candidate.
    best = max(candidates, key=lambda c: (c['macro_f1'], c['correct']))
    x = descriptors[best['style']]
    preds = [predict(x[train], y[train], x[i], best['method']) for i in val]
    report = dict(dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),classes=names,
                  selection='Train-only leave-one-segment-out macro F1, then correct count, then fixed order',
                  candidates=candidates, selected=[best['style'],best['method']],
                  validation=scores(y[val],preds,len(names)), train_ids=ids[train].tolist(),
                  validation_ids=ids[val].tolist(), independent_test=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (out / 'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['segment_id','legacy_label','prediction','correct'])
        writer.writerows((ids[i],names[y[i]],names[p],int(p==y[i])) for i,p in zip(val,preds))
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='Directory containing frozen dataset.npz and dataset.json')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.dataset, args.output)
