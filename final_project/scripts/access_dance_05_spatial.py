"""Compare GRU, Square CNN+GRU and trainable axial Hex7+GRU.

Uses the exact saved dataset/split from access_dance_04_gru.py. No instructor
module, video decoder, dataset regeneration or external dependency is needed.
  python access_dance_05_spatial.py run
  python access_dance_05_spatial.py predict --run MODEL_DIRECTORY --out NEW.csv

Square and hex models encode the same nine 3D joints on equal-area XY cells.
Z is a feature, not depth slicing. This is not the complete HPM-Net.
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


SCHEMA = "access_dance_spatial_comparison_v1"
HEX_OFFSETS = ((0, 0), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
KINDS = ("gru", "square_cnn_gru", "hex7_gru")
LIMITATIONS = baseline.LIMITATIONS + [
    "One predeclared seed is run; initialization variance is not estimated.",
    "Spatial models change representation and add parameters relative to the coordinate GRU.",
    "Square has 9 spatial weights per channel pair, Hex has 7; widths and temporal heads match but parameter counts/FLOPs do not.",
    "Grid bounds use training poses only plus half a cell; out-of-domain validation joints are omitted and counted.",
    "Hex is an axial XY lattice with Z as a channel; no depth slicing, particle kernel, relationship learning or pose refinement is implemented here.",
    "Nearest-cell rasterization is fixed preprocessing; only neural weights, not input cell assignments, are trained.",
]


class HexConv2d(nn.Module):
    """Trainable [C_out,C_in,7] cross-correlation on axial (q,r) cells.

    Tensor axes are [batch, channel, r, q]. The sparse 3x3 implementation is
    equivalent to a gather on the centre and six *physical hex* neighbours.
    Only seven independent weights exist, including at boundary zero padding.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 7))
        self.bias = nn.Parameter(torch.empty(out_channels))
        basis = torch.zeros(7, 3, 3)
        for k, (dq, dr) in enumerate(HEX_OFFSETS):
            basis[k, dr + 1, dq + 1] = 1
        self.register_buffer("axial_basis", basis)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(in_channels * 7)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, cells):
        kernel = torch.einsum("oik,khw->oihw", self.weight, self.axial_basis)
        return F.conv2d(cells, kernel, self.bias, padding=1)


def cell_coordinates(xy, pitch, geometry):
    if geometry == "square":
        return torch.floor(xy / pitch + 0.5).long()
    if geometry != "hex":
        raise ValueError("Unknown grid geometry.")
    spacing = pitch * math.sqrt(2 / math.sqrt(3))
    r = 2 * xy[..., 1] / (math.sqrt(3) * spacing)
    q = xy[..., 0] / spacing - r / 2
    cube = torch.stack((q, r, -q-r), dim=-1)
    rounded = torch.round(cube)
    repair = (rounded - cube).abs().argmax(dim=-1, keepdim=True)
    corrected = rounded.gather(-1, repair) - rounded.sum(dim=-1, keepdim=True)
    return rounded.scatter(-1, repair, corrected)[..., :2].long()


def fit_grid(training_features, training_lengths, pitch=0.5):
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("Grid pitch must be positive.")
    tokens = np.concatenate([track[:int(length)] for track, length in zip(training_features, training_lengths)])
    joints = tokens.reshape(-1, len(baseline.JOINTS), len(baseline.CHANNELS))
    xy = joints[..., :2][joints[..., 7] > 0.5]
    if not len(xy):
        raise ValueError("No valid training joints for spatial calibration.")
    lower, upper = xy.min(axis=0) - pitch / 2, xy.max(axis=0) + pitch / 2
    corners = torch.tensor([[x, y] for x in (lower[0], upper[0]) for y in (lower[1], upper[1])], dtype=torch.float64)
    config = dict(pitch=float(pitch), theoretical_cell_area=float(pitch**2),
                  bounds_xy=[float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1])],
                  bound_rule="training valid XY min/max plus half a cell; validation never used",
                  halo_index_cells=3, hex_offset_order=[list(offset) for offset in HEX_OFFSETS], geometry={})
    for geometry in ("square", "hex"):
        coords = cell_coordinates(corners, pitch, geometry)
        lo, hi = coords.min(dim=0).values - 3, coords.max(dim=0).values + 3
        width, height = int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)
        if width * height > 4096:
            raise ValueError("Grid exceeds 4096 cells; inspect training outliers or choose a larger pitch.")
        config["geometry"][geometry] = dict(q_min=int(lo[0]), r_min=int(lo[1]), width=width,
                                              height=height, stored_cells=width * height)
    return config


class SpatialGRU(baseline.SegmentGRU):
    def __init__(self, input_size, hidden_size, num_classes, geometry, grid_config, spatial_channels=8):
        if input_size != len(baseline.JOINTS) * len(baseline.CHANNELS) or spatial_channels != 8:
            raise ValueError("This controlled comparison uses nine joints, eight features and eight spatial channels.")
        # Initialize the same 72-input GRU/head *before* the extra spatial layers.
        super().__init__(input_size, hidden_size, num_classes)
        self.geometry, self.grid_config = geometry, grid_config
        self.spatial_channels = spatial_channels
        channels = len(baseline.CHANNELS) + len(baseline.JOINTS)
        if geometry == "square":
            conv = lambda n_in, n_out: nn.Conv2d(n_in, n_out, 3, padding=1)
        elif geometry == "hex":
            conv = HexConv2d
        else:
            raise ValueError("Unknown grid geometry.")
        self.conv1 = conv(channels, spatial_channels)
        self.conv2 = conv(spatial_channels, spatial_channels)

    def rasterize(self, features):
        n, t, _ = features.shape
        points = features.reshape(n*t, len(baseline.JOINTS), len(baseline.CHANNELS))
        xy = points[..., :2]
        spec = self.grid_config["geometry"][self.geometry]
        xmin, xmax, ymin, ymax = self.grid_config["bounds_xy"]
        valid = ((points[..., 7] > 0.5) & (xy[..., 0] >= xmin) & (xy[..., 0] <= xmax)
                 & (xy[..., 1] >= ymin) & (xy[..., 1] <= ymax))
        coords = cell_coordinates(xy, self.grid_config["pitch"], self.geometry)
        q, r = coords[..., 0] - spec["q_min"], coords[..., 1] - spec["r_min"]
        valid &= (q >= 0) & (q < spec["width"]) & (r >= 0) & (r < spec["height"])
        indices = (r * spec["width"] + q).clamp(0, spec["stored_cells"] - 1)
        normalized = ((features - self.feature_mean) / self.feature_scale).reshape_as(points)
        identity = torch.eye(len(baseline.JOINTS), dtype=features.dtype, device=features.device)
        identity = identity.unsqueeze(0).expand(n*t, -1, -1)
        values = torch.cat((normalized, identity), dim=-1).transpose(1, 2)
        values = values * valid[:, None]
        grid = features.new_zeros(n*t, values.shape[1], spec["stored_cells"])
        grid.scatter_add_(2, indices[:, None].expand_as(values), values)
        count = features.new_zeros(n*t, 1, spec["stored_cells"])
        count.scatter_add_(2, indices[:, None], valid[:, None].to(features.dtype))
        # Collisions average features and joint-identity channels; no joint is silently overwritten.
        grid = grid / count.clamp_min(1)
        return grid.reshape(n*t, values.shape[1], spec["height"], spec["width"]), indices, valid

    def forward(self, features, lengths):
        n, t, _ = features.shape
        grid, indices, valid = self.rasterize(features)
        encoded = F.relu(self.conv2(F.relu(self.conv1(grid)))).flatten(2)
        per_joint = encoded.gather(2, indices[:, None].expand(-1, self.spatial_channels, -1)).transpose(1, 2)
        per_joint = per_joint * valid[..., None]
        sequence = per_joint.reshape(n, t, -1)
        packed = pack_padded_sequence(sequence, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])


def make_model(kind, model_config, grid_config):
    if kind == "gru":
        return baseline.SegmentGRU(**model_config)
    return SpatialGRU(**model_config, geometry="square" if kind == "square_cnn_gru" else "hex", grid_config=grid_config)


def load_model(directory):
    saved = torch.load(Path(directory) / "checkpoint.pt", map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA or saved["kind"] not in KINDS:
        raise ValueError("Unsupported spatial comparison checkpoint.")
    model = make_model(saved["kind"], saved["model_config"], saved["grid_config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


def grid_diagnostics(data, config):
    points = data["features"].reshape(*data["features"].shape[:2], len(baseline.JOINTS), 8)
    xmin, xmax, ymin, ymax = config["bounds_xy"]
    reports = {}
    for role in ("train", "validation"):
        selected = np.flatnonzero(data["split"] == role)
        observed = np.concatenate([points[i, :int(data["lengths"][i])] for i in selected])
        valid = observed[..., 7] > 0.5
        xy = observed[..., :2]
        inside = (xy[..., 0] >= xmin) & (xy[..., 0] <= xmax) & (xy[..., 1] >= ymin) & (xy[..., 1] <= ymax)
        reports[role] = dict(valid_joint_observations=int(valid.sum()), omitted_outside_domain=int((valid & ~inside).sum()),
                             retained_fraction=float((valid & inside).sum() / valid.sum()))
    return reports


def train_one(kind, directory, grid_config, epochs=200, patience=40, hidden_size=32, seed=42, learning_rate=0.003):
    directory = Path(directory)
    if (directory / "checkpoint.pt").exists():
        raise ValueError("Refusing to replace an existing checkpoint.")
    data, manifest = baseline.load_dataset(directory)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = np.flatnonzero(data["split"] == "train")
    validation = np.flatnonzero(data["split"] == "validation")
    classes = manifest["classes"]
    config = dict(input_size=manifest["input_size"], hidden_size=hidden_size, num_classes=len(classes))
    model = make_model(kind, config, grid_config)
    mean, scale = baseline.training_statistics(data["features"][train], data["lengths"][train])
    model.feature_mean.copy_(torch.from_numpy(mean))
    model.feature_scale.copy_(torch.from_numpy(scale))
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    x, lengths, y = (torch.from_numpy(data[key]) for key in ("features", "lengths", "labels"))
    counts = np.bincount(data["labels"][train], minlength=len(classes))
    if not len(train) or not len(validation) or np.any(counts == 0):
        raise ValueError("Each class needs a training example and validation partition must be nonempty.")
    weights = torch.tensor(len(train) / (len(classes) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.001)
    with torch.no_grad():
        initial_loss = float(criterion(model(x[train], lengths[train]), y[train]))
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history, first_kernel_gradients, first_offset_gradients = [], {}, {}
    largest_kernel_gradient = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x[train], lengths[train]), y[train])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss.")
        loss.backward()
        for name, parameter in model.named_parameters():
            if name.startswith("conv") and name.endswith("weight"):
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise ValueError("Spatial weights do not receive finite gradients.")
                grad = float(parameter.grad.abs().max())
                largest_kernel_gradient = max(largest_kernel_gradient, grad)
                if epoch == 1:
                    first_kernel_gradients[name] = grad
                    first_offset_gradients[name] = parameter.grad.flatten(2).abs().amax(dim=(0, 1)).tolist()
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        if not math.isfinite(grad_norm):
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
                            train_accuracy=train_accuracy, validation_accuracy=val_accuracy, gradient_norm=grad_norm))
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(f"{kind:15} epoch {epoch:3}: loss {train_loss:.4f}; internal validation {val_accuracy:.0%}", flush=True)
        if stale >= patience:
            break
    last_logits = logits.detach().numpy().copy()
    last_kernel_changes = {name: float((parameter.detach() - initial[name]).abs().max())
                           for name, parameter in model.named_parameters() if name.startswith("conv") and name.endswith("weight")}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        reference = model(x, lengths)
        selected_loss = float(criterion(reference[train], y[train]))
    selected_changes = {name: float((parameter.detach() - initial[name]).abs().max())
                        for name, parameter in model.named_parameters() if name.startswith("conv") and name.endswith("weight")}
    selected_offset_changes = {name: (parameter.detach() - initial[name]).flatten(2).abs().amax(dim=(0, 1)).tolist()
                               for name, parameter in model.named_parameters() if name.startswith("conv") and name.endswith("weight")}
    if kind != "gru" and (largest_kernel_gradient <= 0 or not all(change > 0 for change in selected_changes.values())):
        raise ValueError("Spatial kernels did not learn; a drawing is not a trained convolution.")
    if history[-1]["train_loss"] >= initial_loss:
        raise ValueError("Training did not reduce loss.")
    saved = dict(schema=SCHEMA, kind=kind, state_dict=model.state_dict(), model_config=config,
                 grid_config=grid_config, classes=classes, feature_config=manifest["feature_config"],
                 dataset_sha256=manifest["dataset_sha256"], seed=seed, best_epoch=best_epoch,
                 training_clip_ids=[manifest["segments"][i]["clip_id"] for i in train],
                 validation_clip_ids=[manifest["segments"][i]["clip_id"] for i in validation])
    torch.save(saved, directory / "checkpoint.pt")
    restored, _ = load_model(directory)
    with torch.no_grad():
        restored_logits = restored(x, lengths)
    torch.testing.assert_close(reference, restored_logits, rtol=1e-6, atol=1e-6)
    spatial_parameters = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith("conv"))
    kernel_parameters = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith("conv") and name.endswith("weight"))
    report = dict(schema=SCHEMA, kind=kind, seed=seed, device="cpu", python_version=sys.version.split()[0],
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__), model_config=config,
                  parameter_count=sum(p.numel() for p in model.parameters()), spatial_parameter_count=spatial_parameters,
                  spatial_kernel_weight_count=kernel_parameters, offsets_per_kernel=0 if kind == "gru" else (9 if kind == "square_cnn_gru" else 7),
                  requested_epochs=epochs, completed_epochs=len(history), best_epoch=best_epoch, patience=patience,
                  learning_rate=learning_rate, weight_decay=0.001, initial_training_loss=initial_loss,
                  selected_training_loss=selected_loss, last_epoch_training_loss=history[-1]["train_loss"],
                  train=baseline.metrics(data["labels"][train], reference[train].numpy(), classes),
                  validation=baseline.metrics(data["labels"][validation], reference[validation].numpy(), classes),
                  last_epoch_train=baseline.metrics(data["labels"][train], last_logits[train], classes),
                  last_epoch_validation=baseline.metrics(data["labels"][validation], last_logits[validation], classes),
                  checkpoint_reload_maximum_logit_error=float((reference - restored_logits).abs().max()),
                  first_epoch_kernel_gradient_maximum=first_kernel_gradients,
                  first_epoch_per_offset_gradient_maximum=first_offset_gradients,
                  selected_kernel_weight_changes=selected_changes, last_epoch_kernel_weight_changes=last_kernel_changes,
                  selected_per_offset_weight_changes=selected_offset_changes,
                  spatial_architecture=None if kind == "gru" else dict(layers=2, input_channels=17,
                       output_channels=8, joint_features_to_gru=72, cell_features="eight normalized pose features plus nine joint-identity channels"),
                  normalization_fit_clip_ids=saved["training_clip_ids"], grid_fit_clip_ids=saved["training_clip_ids"],
                  checkpoint_selection="lowest unweighted validation cross entropy; no tuning on an independent test set",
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
        raise ValueError("Refusing to replace existing predictions.")
    torch.set_num_threads(1)
    data, manifest = baseline.load_dataset(directory)
    model, saved = load_model(directory)
    if (saved["dataset_sha256"] != manifest["dataset_sha256"] or saved["classes"] != manifest["classes"]
            or saved["feature_config"] != manifest["feature_config"]):
        raise ValueError("Checkpoint and frozen dataset do not match.")
    with torch.no_grad():
        scores = torch.softmax(model(torch.from_numpy(data["features"]), torch.from_numpy(data["lengths"])), dim=1).numpy()
    records = []
    for segment, probabilities in zip(manifest["segments"], scores):
        guess = saved["classes"][int(probabilities.argmax())]
        row = dict(model=saved["kind"], clip_id=segment["clip_id"], source_id=segment["source_id"],
                   split=segment["split"], start_frame=segment["start_frame"], stop_frame_exclusive=segment["stop_frame_exclusive"],
                   annotation=segment["label"], prediction=guess, correct=guess == segment["label"],
                   softmax_score=float(probabilities.max()))
        row.update({f"score_{name}": float(score) for name, score in zip(saved["classes"], probabilities)})
        records.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Predicted {len(records)} annotated intervals with reloaded {saved['kind']} checkpoint -> {out.name}", flush=True)
    return records


def write_comparison(out, reports, manifest, grid_config, diagnostics):
    rows = []
    predictions = []
    for kind, report in zip(KINDS, reports):
        rows.append(dict(model=kind, parameters=report["parameter_count"],
                         kernel_weights=report["spatial_kernel_weight_count"], best_epoch=report["best_epoch"],
                         train_correct=report["train"]["correct"], train_samples=report["train"]["samples"],
                         train_accuracy=report["train"]["accuracy"], validation_correct=report["validation"]["correct"],
                         validation_samples=report["validation"]["samples"], validation_accuracy=report["validation"]["accuracy"],
                         validation_macro_f1=report["validation"]["macro_f1"],
                         reload_error=report["checkpoint_reload_maximum_logit_error"]))
        with (out / kind / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            predictions.extend(csv.DictReader(stream))
    baseline.write_json(out / "comparison.json", dict(schema=SCHEMA, dataset_sha256=manifest["dataset_sha256"],
                        classes=manifest["classes"], frozen_segments=manifest["segments"],
                        comparison=rows, grid_config=grid_config, grid_diagnostics=diagnostics,
                        independent_test_set=False, limitations=LIMITATIONS))
    for filename, records in (("comparison.csv", rows), ("predictions_all_models.csv", predictions)):
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    table = "".join(f"<tr><td>{html.escape(row['model'])}</td><td>{row['parameters']:,}</td>"
                    f"<td>{row['best_epoch']}</td><td>{row['train_correct']}/{row['train_samples']}</td>"
                    f"<td>{row['validation_correct']}/{row['validation_samples']} ({row['validation_accuracy']:.0%})</td>"
                    f"<td>{row['validation_macro_f1']:.3f}</td></tr>" for row in rows)
    details = "".join(f"<tr><td>{html.escape(row['model'])}</td><td>{html.escape(row['clip_id'])}</td>"
                      f"<td>{html.escape(row['annotation'])}</td><td>{html.escape(row['prediction'])}</td></tr>"
                      for row in predictions if row["split"] == "validation")
    omitted = diagnostics["validation"]["omitted_outside_domain"]
    valid = diagnostics["validation"]["valid_joint_observations"]
    train_count, validation_count = rows[0]["train_samples"], rows[0]["validation_samples"]
    page = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>ACCESS DANCE 모델 비교</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1080px;margin:40px auto;padding:0 24px;color:#203040}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{border:1px solid #d4dce2;padding:9px;text-align:left}}th{{background:#eef4f7}}strong{{color:#9c351d}}code{{background:#eef4f7;padding:3px}}a{{color:#086b90}}</style>
<h1>ACCESS DANCE · GRU / Square CNN / Hex7 비교</h1>
<p>동일한 관절 데이터, 학습 {train_count}구간·검증 {validation_count}구간을 사용했습니다. 실제 실행 seed: {reports[0]['seed']}.
모든 모델은 검증 손실이 가장 낮은 시점의 저장 모델로 평가했습니다.</p>
<table><tr><th>모델</th><th>파라미터</th><th>선택 epoch</th><th>학습 정답</th><th>내부 검증 정답</th><th>검증 macro-F1</th></tr>{table}</table>
<p>Square는 실제 3×3 Conv2d 두 층입니다. Hex7은 축 좌표 (q,r)의 중심+6이웃에 채널별 학습 가중치를 적용하는 두 층입니다.
두 공간 모델은 같은 17개 입력 채널, 8개 출력 채널, 관절별 특징 추출 및 32 hidden GRU를 사용합니다.
셀 면적은 동일하지만 커널 수와 총 파라미터 수는 다릅니다. Z는 특징 채널이며 깊이 슬라이싱은 아닙니다.</p>
<p>격자 범위는 학습 관절에서만 정했습니다. 공통 XY 영역 밖의 검증 관절 {omitted}/{valid}개는 공간 모델에서 제외했습니다.
이 차이와 격자화·추가 파라미터가 함께 영향을 주므로 결과를 순수한 격자 모양의 효과로 해석하면 안 됩니다.</p>
<p><strong>단일 영상의 내부 검증입니다.</strong> 같은 영상의 반복 안무가 양쪽에 포함됩니다. 클래스당 검증 구간이 하나라 정답 하나에 정확도가 25%p 변합니다.
검증 자료는 모델 선택에도 사용했으며 독립 테스트는 없습니다. 다른 사람·영상에 대한 일반화나 육각 구조의 우월성을 입증하지 않습니다.
입자 커널·관계 학습·3D 보정·연속 행동 탐지는 이번 구현에 포함되지 않습니다.</p>
<h2>검증 {validation_count}구간의 예측</h2><table><tr><th>모델</th><th>구간</th><th>수동 라벨</th><th>예측</th></tr>{details}</table>
<p><a href="comparison.csv">비교 CSV</a> · <a href="predictions_all_models.csv">전체 예측 CSV</a> · <a href="comparison.json">설정·분할·한계 JSON</a></p></html>"""
    (out / "comparison.html").write_text(page, encoding="utf-8")
    return rows


def run_comparison(dataset, out, epochs=200, patience=40, hidden_size=32, seed=42, learning_rate=0.003, pitch=0.5):
    if min(epochs, patience, hidden_size) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training settings must be positive.")
    dataset, out = Path(dataset).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError("Choose a new comparison directory; existing outputs are never replaced.")
    data, manifest = baseline.load_dataset(dataset)
    if len(manifest["classes"]) < 2:
        raise ValueError("At least two classes are required.")
    for entry in manifest["provenance"].values():
        if baseline.sha256(entry["path"]) != entry["sha256"]:
            raise ValueError("Source data changed since the GRU dataset was built; rebuild explicitly before comparing.")
    train = np.flatnonzero(data["split"] == "train")
    validation = np.flatnonzero(data["split"] == "validation")
    if not len(train) or not len(validation):
        raise ValueError("Training and validation intervals are required.")
    for i in train:
        for j in validation:
            a, b = manifest["segments"][i], manifest["segments"][j]
            if a["source_id"] == b["source_id"] and max(a["start_frame"], b["start_frame"]) < min(a["stop_frame_exclusive"], b["stop_frame_exclusive"]):
                raise ValueError("Training and validation frames overlap.")
    torch.set_num_threads(1)
    grid = fit_grid(data["features"][train], data["lengths"][train], pitch)
    diagnostics = grid_diagnostics(data, grid)
    out.mkdir(parents=True)
    baseline.write_json(out / "grid_report.json", dict(config=grid, diagnostics=diagnostics,
                        fit_clip_ids=[manifest["segments"][i]["clip_id"] for i in train]))
    reports = []
    for kind in KINDS:
        directory = out / kind
        directory.mkdir()
        for filename in ("dataset.npz", "dataset.json"):
            shutil.copyfile(dataset / filename, directory / filename)
        reports.append(train_one(kind, directory, grid, epochs, patience, hidden_size, seed, learning_rate))
    rows = write_comparison(out, reports, manifest, grid, diagnostics)
    print(json.dumps(rows, indent=2), flush=True)
    print("LIMIT: same-video validation used for model selection; no independent test set.")
    return rows


def main(argv=None):
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="command", required=True)
    run = modes.add_parser("run")
    run.add_argument("--dataset", type=Path, default=root / "data/output/ACCESS_DANCE_GRU/20261130_baseline_seed42")
    run.add_argument("--out", type=Path)
    run.add_argument("--epochs", type=int, default=200)
    run.add_argument("--patience", type=int, default=40)
    run.add_argument("--hidden-size", type=int, default=32)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--learning-rate", type=float, default=0.003)
    run.add_argument("--pitch", type=float, default=0.5)
    prediction = modes.add_parser("predict")
    prediction.add_argument("--run", type=Path, required=True, help="One model directory, containing its frozen dataset and checkpoint")
    prediction.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            predict(args.run, args.out)
        else:
            out = args.out or root / "data/output/ACCESS_DANCE_SPATIAL" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
            print(f"Comparison directory: {out.resolve()}", flush=True)
            run_comparison(args.dataset, out, args.epochs, args.patience, args.hidden_size, args.seed, args.learning_rate, args.pitch)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())
