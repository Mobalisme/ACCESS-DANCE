"""Unbounded local lattice tiles and Hexagonal Depth Slicing comparison.

  python access_dance_06_depth.py run
  python access_dance_06_depth.py predict --run MODEL_DIRECTORY --out NEW.csv

Uses the frozen GRU dataset. All four models are retrained with the same split,
seed and selection policy. Existing scripts/checkpoints are never overwritten.
Spatial queries cover a joint-centred 5x5 receptive field on an infinite lattice.
Depth slicing uses 5 local Z slices, shared Hex7 per slice, and trainable 3-slice
depth fusion in each of two blocks. This is not full HPM-Net or 3D refinement.
"""
import argparse
import copy
import csv
from datetime import datetime
import html
import json
import math
from pathlib import Path
import random
import shutil
import sys
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence

import access_dance_04_gru as baseline
import access_dance_05_spatial as spatial


SCHEMA = "access_dance_local_depth_v1"
KINDS = ("gru", "square_cnn_gru", "hex7_gru", "hex_depth_gru")
LIMITATIONS = baseline.LIMITATIONS + [
    "One seed, one video and four validation intervals; no independent test or statistical superiority claim.",
    "Validation is reused for checkpoint selection and for comparisons across model architectures.",
    "Equal-area XY cells and common GRU widths do not match all parameter counts, compute or representations.",
    "Local tiles retain every valid query joint; visibility/missing-frame masks still apply.",
    "Fixed nearest XY cells and Z slices are preprocessing; slice boundaries are not learned.",
    "Z is an estimated MediaPipe coordinate, not measured depth ground truth.",
    "Depth slicing adds shared within-slice Hex7 and learned adjacent-slice fusion, but no particles, relationship learning or pose refinement.",
]


def lattice_config(pitch=0.5, depth_pitch=0.5):
    if not np.isfinite([pitch, depth_pitch]).all() or min(pitch, depth_pitch) <= 0:
        raise ValueError("XY and depth pitches must be finite and positive.")
    return dict(pitch=float(pitch), depth_pitch=float(depth_pitch), theoretical_cell_area=float(pitch**2),
                origin_xyz=[0.0, 0.0, 0.0], xy_radius=2, depth_radius=2, tile_side=5,
                xy_extent="unbounded integer lattice; local receptive fields only",
                depth_extent="unbounded integer Z slices; five local slices per joint query",
                coordinate_fit="no data-dependent extent fitting or clamping",
                hex_offset_order=[list(offset) for offset in spatial.HEX_OFFSETS],
                depth_offsets=[-1, 0, 1], depth_rule="floor(Z / depth_pitch + 0.5)",
                feature_units="shoulder widths; Z is shoulder-relative before feature standardization")


def local_tiles(features, lengths, feature_mean, feature_scale, config, geometry, depth=False):
    """Rasterize only two-layer receptive fields; each valid joint is a query.

    Index bounds restrict the influence of peers on a query, never the inclusion
    of the peer itself: every valid peer also has its own query tile. Storage
    depends on query count, not absolute XYZ range or inter-joint separation.
    """
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite input features.")
    n, t, width = features.shape
    if width != 72 or lengths.shape != (n,) or bool(((lengths < 1) | (lengths > t)).any()):
        raise ValueError("Expected [batch,time,72] features and valid sequence lengths.")
    points = features.reshape(n*t, 9, 8)
    time_valid = (torch.arange(t, device=features.device)[None] < lengths.to(features.device)[:, None]).reshape(-1)
    valid = (points[..., 7] > 0.5) & time_valid[:, None]
    frame_ids, joint_ids = valid.nonzero(as_tuple=True)
    coords = spatial.cell_coordinates(points[..., :2], config["pitch"], geometry)
    if depth:
        z = torch.floor(points[..., 2] / config["depth_pitch"] + 0.5).long()
        coords = torch.cat((coords, z[..., None]), dim=-1)
    centers = coords[frame_ids, joint_ids]
    shape = (len(frame_ids), 17, 5, 5, 5) if depth else (len(frame_ids), 17, 5, 5)
    if not len(frame_ids):
        return features.new_zeros(shape), frame_ids, joint_ids, centers
    delta = coords[frame_ids] - centers[:, None]
    inside = valid[frame_ids] & (delta.abs() <= 2).all(dim=-1)
    indices = (delta[..., 1]+2)*5 + delta[..., 0]+2
    cells, center_index = 25, 12
    if depth:
        indices = (delta[..., 2]+2)*25 + indices
        cells, center_index = 125, 62
    # Clamping only dummy peer indices permits a vectorized scatter. Peers
    # outside a query receptive field have zero weight, not clamped positions.
    indices = indices.clamp(0, cells-1)
    normalized = ((features - feature_mean) / feature_scale).reshape_as(points)
    identities = torch.eye(9, dtype=features.dtype, device=features.device).expand(len(frame_ids), -1, -1)
    values = torch.cat((normalized[frame_ids], identities), dim=-1).transpose(1, 2)
    values = values * inside[:, None]
    tiles = features.new_zeros(len(frame_ids), 17, cells)
    tiles.scatter_add_(2, indices[:, None].expand_as(values), values)
    counts = features.new_zeros(len(frame_ids), 1, cells)
    counts.scatter_add_(2, indices[:, None], inside[:, None].to(features.dtype))
    if not bool((counts[:, 0, center_index] > 0).all()):
        raise ValueError("A valid query was lost during rasterization.")
    tiles = tiles / counts.clamp_min(1)
    return tiles.reshape(shape), frame_ids, joint_ids, centers


class LocalSpatialGRU(spatial.SpatialGRU):
    def __init__(self, input_size, hidden_size, num_classes, geometry, grid_config):
        super().__init__(input_size, hidden_size, num_classes, geometry, grid_config)

    def rasterize_local(self, features, lengths):
        return local_tiles(features, lengths, self.feature_mean, self.feature_scale, self.grid_config, self.geometry)

    def encode_tiles(self, tiles):
        return F.relu(self.conv2(F.relu(self.conv1(tiles))))[:, :, 2, 2]

    def forward(self, features, lengths):
        n, t, _ = features.shape
        tiles, frames, joints, _ = self.rasterize_local(features, lengths)
        sequence = features.new_zeros(n*t, 9, 8)
        if len(tiles):
            # No batch normalization: tiles cannot influence another query.
            encoded = torch.cat([self.encode_tiles(chunk) for chunk in tiles.split(256)], dim=0)
            sequence[frames, joints] = encoded
        packed = pack_padded_sequence(sequence.reshape(n, t, 72), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])


class DepthSlicedGRU(LocalSpatialGRU):
    def __init__(self, input_size, hidden_size, num_classes, grid_config):
        super().__init__(input_size, hidden_size, num_classes, "hex", grid_config)
        # Existing Hex7 weights remain shared across every Z slice. Only these
        # two depth-axis convolutions are added to the local Hex7 model.
        self.depth1 = nn.Conv3d(8, 8, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.depth2 = nn.Conv3d(8, 8, kernel_size=(3, 1, 1), padding=(1, 0, 0))

    def rasterize_local(self, features, lengths):
        return local_tiles(features, lengths, self.feature_mean, self.feature_scale, self.grid_config, "hex", depth=True)

    @staticmethod
    def within_slices(tiles, layer):
        batch, channels, depth, height, width = tiles.shape
        planes = tiles.permute(0, 2, 1, 3, 4).reshape(batch*depth, channels, height, width)
        encoded = layer(planes)
        return encoded.reshape(batch, depth, encoded.shape[1], height, width).permute(0, 2, 1, 3, 4)

    def encode_tiles(self, tiles):
        first = F.relu(self.depth1(self.within_slices(tiles, self.conv1)))
        second = F.relu(self.depth2(self.within_slices(first, self.conv2)))
        return second[:, :, 2, 2, 2]


def make_model(kind, config, grid_config):
    if kind == "gru":
        return baseline.SegmentGRU(**config)
    if kind == "hex_depth_gru":
        return DepthSlicedGRU(**config, grid_config=grid_config)
    if kind not in ("square_cnn_gru", "hex7_gru"):
        raise ValueError("Unsupported model kind.")
    return LocalSpatialGRU(**config, geometry="square" if kind == "square_cnn_gru" else "hex", grid_config=grid_config)


def load_model(directory):
    saved = torch.load(Path(directory) / "checkpoint.pt", map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA:
        raise ValueError("Unsupported depth comparison checkpoint.")
    model = make_model(saved["kind"], saved["model_config"], saved["grid_config"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved


def coverage_report(data, config):
    reports = {}
    features = torch.from_numpy(data["features"])
    lengths = torch.from_numpy(data["lengths"])
    for role in ("train", "validation"):
        idx = np.flatnonzero(data["split"] == role)
        x, lens = features[idx], lengths[idx]
        mask = (torch.arange(x.shape[1])[None] < lens[:, None])[:, :, None]
        points = x.reshape(*x.shape[:2], 9, 8)
        valid = (points[..., 7] > 0.5) & mask
        expected = int(valid.sum())
        entries = {}
        for kind in KINDS[1:]:
            depth = kind == "hex_depth_gru"
            tiles, frames, joints, centers = local_tiles(x, lens, torch.zeros(72), torch.ones(72), config,
                         "square" if kind == "square_cnn_gru" else "hex", depth)
            if len(frames) != expected:
                raise ValueError("Local lattice lost valid joint observations.")
            entries[kind] = dict(retained_valid_observations=len(frames), omitted_outside_domain=0,
                                 tile_shape=list(tiles.shape[1:]), local_cells_per_query=125 if depth else 25)
            if depth:
                entries[kind]["occupied_global_depth_indices"] = torch.unique(centers[:, 2]).tolist()
        reports[role] = dict(valid_joint_observations=expected, annotated_joint_observations=int(lens.sum())*9,
                             excluded_by_existing_visibility_or_missing_mask=int(lens.sum())*9-expected,
                             spatial_models=entries)
    return reports


def train_one(kind, directory, grid, epochs=200, patience=40, hidden_size=32, seed=42, learning_rate=0.003):
    directory = Path(directory)
    if (directory / "checkpoint.pt").exists():
        raise ValueError("Refusing to replace a checkpoint.")
    data, manifest = baseline.load_dataset(directory)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = np.flatnonzero(data["split"] == "train")
    validation = np.flatnonzero(data["split"] == "validation")
    classes = manifest["classes"]
    counts = np.bincount(data["labels"][train], minlength=len(classes))
    if not len(validation) or np.any(counts == 0):
        raise ValueError("Each class must have training examples and validation must be nonempty.")
    config = dict(input_size=manifest["input_size"], hidden_size=hidden_size, num_classes=len(classes))
    model = make_model(kind, config, grid)
    mean, scale = baseline.training_statistics(data["features"][train], data["lengths"][train])
    model.feature_mean.copy_(torch.from_numpy(mean))
    model.feature_scale.copy_(torch.from_numpy(scale))
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    x, lengths, y = (torch.from_numpy(data[key]) for key in ("features", "lengths", "labels"))
    weights = torch.tensor(len(train)/(len(classes)*counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.001)
    with torch.no_grad():
        initial_loss = float(criterion(model(x[train], lengths[train]), y[train]))
    history, first_gradients = [], {}
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x[train], lengths[train]), y[train])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss.")
        loss.backward()
        for name, p in model.named_parameters():
            if name.startswith(("conv", "depth")) and name.endswith("weight"):
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise ValueError(f"Missing/nonfinite gradient: {name}")
                if epoch == 1:
                    first_gradients[name] = p.grad.flatten(2).abs().amax(dim=(0, 1)).tolist()
        gradient_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        if not math.isfinite(gradient_norm):
            raise ValueError("Nonfinite gradients.")
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, lengths)
            train_loss = float(criterion(logits[train], y[train]))
            val_loss = float(F.cross_entropy(logits[validation], y[validation]))
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Nonfinite evaluation loss.")
        train_accuracy = float((logits[train].argmax(1) == y[train]).float().mean())
        val_accuracy = float((logits[validation].argmax(1) == y[validation]).float().mean())
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                            train_accuracy=train_accuracy, validation_accuracy=val_accuracy, gradient_norm=gradient_norm))
        if val_loss < best_loss-1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(f"{kind:15} epoch {epoch:3}: loss {train_loss:.4f}; internal validation {val_accuracy:.0%}", flush=True)
        if stale >= patience:
            break
    last_logits = logits.detach().numpy().copy()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        reference = model(x, lengths)
        selected_loss = float(criterion(reference[train], y[train]))
    changes = {name: (p.detach()-initial[name]).flatten(2).abs().amax(dim=(0, 1)).tolist()
               for name, p in model.named_parameters() if name.startswith(("conv", "depth")) and name.endswith("weight")}
    if any(max(values) <= 0 for values in changes.values()) or history[-1]["train_loss"] >= initial_loss:
        raise ValueError("Training did not update kernels and reduce loss.")
    saved = dict(schema=SCHEMA, kind=kind, model_config=config, grid_config=grid, state_dict=model.state_dict(),
                 classes=classes, feature_config=manifest["feature_config"], dataset_sha256=manifest["dataset_sha256"],
                 seed=seed, best_epoch=best_epoch,
                 training_clip_ids=[manifest["segments"][i]["clip_id"] for i in train],
                 validation_clip_ids=[manifest["segments"][i]["clip_id"] for i in validation])
    torch.save(saved, directory / "checkpoint.pt")
    restored, _ = load_model(directory)
    with torch.no_grad():
        reloaded = restored(x, lengths)
    torch.testing.assert_close(reference, reloaded, rtol=1e-6, atol=1e-6)
    report = dict(schema=SCHEMA, kind=kind, seed=seed, device="cpu", model_config=config,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__), python_version=sys.version.split()[0],
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  depth_parameter_count=sum(p.numel() for name, p in model.named_parameters() if name.startswith("depth")),
                  requested_epochs=epochs, completed_epochs=len(history), best_epoch=best_epoch, patience=patience,
                  learning_rate=learning_rate, weight_decay=0.001, initial_training_loss=initial_loss,
                  selected_training_loss=selected_loss, last_epoch_training_loss=history[-1]["train_loss"],
                  train=baseline.metrics(data["labels"][train], reference[train].numpy(), classes),
                  validation=baseline.metrics(data["labels"][validation], reference[validation].numpy(), classes),
                  last_epoch_train=baseline.metrics(data["labels"][train], last_logits[train], classes),
                  last_epoch_validation=baseline.metrics(data["labels"][validation], last_logits[validation], classes),
                  first_epoch_per_offset_gradient_maximum=first_gradients, selected_per_offset_weight_changes=changes,
                  checkpoint_reload_maximum_logit_error=float((reference-reloaded).abs().max()),
                  normalization_fit_clip_ids=saved["training_clip_ids"], grid_extent_fit_clip_ids=[],
                  checkpoint_selection="lowest unweighted validation cross entropy",
                  dataset_sha256=manifest["dataset_sha256"], independent_test_set=False, limitations=LIMITATIONS)
    baseline.write_json(directory / "training_report.json", report)
    with (directory / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    predict(directory, directory / "predictions.csv")
    return report


def predict(directory, out):
    directory, out = Path(directory), Path(out)
    if out.exists():
        raise ValueError("Refusing to overwrite predictions.")
    torch.set_num_threads(1)
    data, manifest = baseline.load_dataset(directory)
    model, saved = load_model(directory)
    if (saved["dataset_sha256"] != manifest["dataset_sha256"] or saved["classes"] != manifest["classes"]
            or saved["feature_config"] != manifest["feature_config"]):
        raise ValueError("Checkpoint and frozen dataset do not match.")
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(data["features"]), torch.from_numpy(data["lengths"])), dim=1).numpy()
    rows = []
    for segment, scores in zip(manifest["segments"], probabilities):
        guess = saved["classes"][int(scores.argmax())]
        row = dict(model=saved["kind"], clip_id=segment["clip_id"], source_id=segment["source_id"], split=segment["split"],
                   start_frame=segment["start_frame"], stop_frame_exclusive=segment["stop_frame_exclusive"],
                   annotation=segment["label"], prediction=guess, correct=guess==segment["label"], softmax_score=float(scores.max()))
        row.update({f"score_{name}": float(score) for name, score in zip(saved["classes"], scores)})
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reloaded {saved['kind']}: predicted {len(rows)} intervals -> {out.name}", flush=True)
    return rows


def historical_comparison(directory, manifest, reports, grid):
    if directory is None or not (Path(directory)/"comparison.json").is_file():
        return dict(status="not available", comparison=[])
    old = baseline.read_json(Path(directory)/"comparison.json")
    if old["dataset_sha256"] != manifest["dataset_sha256"]:
        return dict(status="omitted: different dataset", comparison=[])
    for kind, report in zip(KINDS[:3], reports[:3]):
        previous = baseline.read_json(Path(directory)/kind/"training_report.json")
        for key in ("seed", "requested_epochs", "patience", "learning_rate", "weight_decay", "model_config"):
            if previous[key] != report[key]:
                return dict(status=f"omitted: different {key}", comparison=[])
    if old["grid_config"]["pitch"] != grid["pitch"]:
        return dict(status="omitted: different XY pitch", comparison=[])
    omitted = old["grid_diagnostics"]["validation"]["omitted_outside_domain"]
    return dict(status=f"same dataset and training settings; old spatial models omitted {omitted} validation observations",
                comparison=old["comparison"], grid_diagnostics=old["grid_diagnostics"])


def write_comparison(out, reports, manifest, grid, coverage, historical):
    rows, predictions = [], []
    for kind, report in zip(KINDS, reports):
        rows.append(dict(model=kind, parameters=report["parameter_count"], depth_parameters=report["depth_parameter_count"],
                         best_epoch=report["best_epoch"], train_correct=report["train"]["correct"], train_samples=report["train"]["samples"],
                         train_accuracy=report["train"]["accuracy"], validation_correct=report["validation"]["correct"],
                         validation_samples=report["validation"]["samples"], validation_accuracy=report["validation"]["accuracy"],
                         validation_macro_f1=report["validation"]["macro_f1"], reload_error=report["checkpoint_reload_maximum_logit_error"]))
        with (out/kind/"predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            predictions.extend(csv.DictReader(stream))
    for filename, records in (("comparison.csv", rows), ("predictions_all_models.csv", predictions)):
        with (out/filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = dict(schema=SCHEMA, seed=reports[0]["seed"], dataset_sha256=manifest["dataset_sha256"],
                   frozen_segments=manifest["segments"], classes=manifest["classes"], comparison=rows,
                   grid_config=grid, coverage=coverage, historical_fixed_grid=historical,
                   training_settings={key: reports[0][key] for key in ("requested_epochs", "patience", "learning_rate", "weight_decay", "model_config")},
                   independent_test_set=False, limitations=LIMITATIONS)
    baseline.write_json(out/"comparison.json", summary)
    table = "".join(f"<tr><td>{html.escape(r['model'])}</td><td>{r['parameters']:,}</td><td>{r['best_epoch']}</td>"
                    f"<td>{r['train_correct']}/{r['train_samples']}</td><td>{r['validation_correct']}/{r['validation_samples']} ({r['validation_accuracy']:.0%})</td>"
                    f"<td>{r['validation_macro_f1']:.3f}</td></tr>" for r in rows)
    val_rows = "".join(f"<tr><td>{html.escape(r['model'])}</td><td>{html.escape(r['clip_id'])}</td><td>{html.escape(r['annotation'])}</td><td>{html.escape(r['prediction'])}</td></tr>"
                       for r in predictions if r['split']=="validation")
    previous_table = "".join(f"<tr><td>{html.escape(r['model'])}</td><td>{r['validation_accuracy']:.0%}</td><td>{r['validation_macro_f1']:.3f}</td></tr>"
                             for r in historical["comparison"])
    n_train, n_val = rows[0]["train_samples"], rows[0]["validation_samples"]
    valid_count = coverage["validation"]["valid_joint_observations"]
    prior_omitted = historical.get("grid_diagnostics", {}).get("validation", {}).get("omitted_outside_domain")
    prior_note = f"이전에는 유효 검증 관측값 {prior_omitted}개가 격자 밖으로 제외됐습니다. " if prior_omitted is not None else ""
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>ACCESS DANCE 깊이 슬라이싱 비교</title>
<style>body{{font:16px/1.75 system-ui,sans-serif;max-width:1100px;margin:36px auto;padding:0 24px;color:#243b4b}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{border:1px solid #d4dde3;padding:9px;text-align:left}}th{{background:#edf4f7}}strong{{color:#9f351b}}a{{color:#086b90}}</style>
<h1>ACCESS DANCE · Hexagonal Depth Slicing</h1><p>같은 관절 데이터와 분할: 학습 {n_train}구간, 내부 검증 {n_val}구간. Seed {reports[0]['seed']}.
네 모델을 같은 학습 설정으로 다시 학습했으며, 검증 손실이 최소인 저장 모델로 평가했습니다.</p>
<table><tr><th>모델</th><th>파라미터</th><th>선택 epoch</th><th>학습 정답</th><th>내부 검증 정답</th><th>검증 macro-F1</th></tr>{table}</table>
<h2>격자 밖 관절 제외 개선</h2><p>고정 경계 대신 각 관절의 5×5 이웃 격자를 계산합니다. 격자 간격과 원점은 고정하고,
입력 위치에 해당하는 정수 셀을 그대로 사용합니다. 검증 좌표로 범위를 학습하거나 경계 셀에 몰아넣지 않습니다.
{prior_note}이번에는 유효 검증 관측값 {valid_count}개를 모두 유지했습니다.
낮은 visibility·결측에 대한 기존 mask는 유지됩니다. 공간 모델은 개선된 동일 방식으로 재학습했습니다.</p>
<h2>실제 깊이 연산</h2><p>원래 어깨 기준 Z를 간격 {grid['depth_pitch']}로 나눈 정수 깊이층에 배치합니다.
각 관절 주변 5개 깊이층에서 같은 Hex7 가중치를 공유하고, 3개 이웃 깊이층을 섞는 학습 가능한 연산을 두 블록에 적용합니다.
이후 해당 XYZ 셀의 특징을 모아 GRU에 전달합니다. 전역 Z 범위 제한 없이 각 관절 주변만 계산합니다.
Z를 2D 특징 채널에 넣기만 한 기존 Hex7과 다릅니다. 깊이 경계 자체는 고정이며, 별도의 3D 정답이나 모션 보정은 없습니다.</p>
<p><strong>단일 영상 내부 검증이며 독립 테스트가 아닙니다.</strong> 클래스당 검증 한 구간으로 정답 하나가 정확도 25%p를 바꾸며,
같은 검증 자료로 모델을 선택하고 구조도 비교했습니다. 파라미터·연산량·표현 차이와 단일 seed의 영향이 섞여 있습니다.
새 사람·영상에 대한 일반화나 깊이 슬라이싱의 우월성을 주장할 수 없습니다.</p>
<h2>이전 고정 격자 결과</h2><p>참고 기록입니다. 이전 공간 모델에는 관절 제외가 있었으므로 새 결과와 조건이 완전히 같지 않습니다.</p>
<table><tr><th>모델</th><th>이전 검증 정확도</th><th>이전 macro-F1</th></tr>{previous_table}</table>
<h2>이번 검증 구간 예측</h2><table><tr><th>모델</th><th>구간</th><th>수동 라벨</th><th>예측</th></tr>{val_rows}</table>
<p><a href="comparison.csv">비교 CSV</a> · <a href="predictions_all_models.csv">전체 예측</a> · <a href="comparison.json">설정·분할·한계</a> · <a href="coverage.json">관절 보존 확인</a></p></html>"""
    (out/"comparison.html").write_text(page, encoding="utf-8")
    return rows


def run_comparison(dataset, out, historical=None, epochs=200, patience=40, hidden_size=32, seed=42, learning_rate=0.003, pitch=0.5, depth_pitch=0.5):
    if min(epochs, patience, hidden_size) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training settings must be positive.")
    dataset, out = Path(dataset).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError("Use a new output directory; existing files are never replaced.")
    data, manifest = baseline.load_dataset(dataset)
    if len(manifest["classes"]) < 2:
        raise ValueError("At least two classes are required.")
    for entry in manifest["provenance"].values():
        if baseline.sha256(entry["path"]) != entry["sha256"]:
            raise ValueError("Input provenance changed; explicitly rebuild the dataset before comparing.")
    train, validation = (np.flatnonzero(data["split"]==role) for role in ("train", "validation"))
    if not len(train) or not len(validation):
        raise ValueError("Both training and validation are required.")
    for i in train:
        for j in validation:
            a, b = manifest["segments"][i], manifest["segments"][j]
            if a["source_id"]==b["source_id"] and max(a["start_frame"], b["start_frame"]) < min(a["stop_frame_exclusive"], b["stop_frame_exclusive"]):
                raise ValueError("Training and validation intervals overlap.")
    torch.set_num_threads(1)
    grid = lattice_config(pitch, depth_pitch)
    coverage = coverage_report(data, grid)
    out.mkdir(parents=True)
    baseline.write_json(out/"coverage.json", dict(grid_config=grid, coverage=coverage, grid_extent_fit_clip_ids=[]))
    reports = []
    for kind in KINDS:
        directory = out/kind
        directory.mkdir()
        for filename in ("dataset.npz", "dataset.json"):
            shutil.copyfile(dataset/filename, directory/filename)
        reports.append(train_one(kind, directory, grid, epochs, patience, hidden_size, seed, learning_rate))
    previous = historical_comparison(historical, manifest, reports, grid)
    rows = write_comparison(out, reports, manifest, grid, coverage, previous)
    print(json.dumps(rows, indent=2), flush=True)
    print("LIMIT: one video; validation used for checkpoint/architecture selection; no independent test set.")
    return rows


def main(argv=None):
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="command", required=True)
    run = modes.add_parser("run")
    run.add_argument("--dataset", type=Path, default=root/"data/output/ACCESS_DANCE_GRU/20261130_baseline_seed42")
    run.add_argument("--historical", type=Path, default=root/"data/output/ACCESS_DANCE_SPATIAL/20261130_comparison_seed42")
    run.add_argument("--out", type=Path)
    run.add_argument("--epochs", type=int, default=200)
    run.add_argument("--patience", type=int, default=40)
    run.add_argument("--hidden-size", type=int, default=32)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--learning-rate", type=float, default=0.003)
    run.add_argument("--pitch", type=float, default=0.5)
    run.add_argument("--depth-pitch", type=float, default=0.5)
    mode = modes.add_parser("predict")
    mode.add_argument("--run", type=Path, required=True)
    mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command=="predict":
            predict(args.run, args.out)
        else:
            out = args.out or root/"data/output/ACCESS_DANCE_DEPTH"/(datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:6])
            print(f"Output: {out.resolve()}", flush=True)
            run_comparison(args.dataset, out, args.historical, args.epochs, args.patience, args.hidden_size,
                           args.seed, args.learning_rate, args.pitch, args.depth_pitch)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    return 0


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())
