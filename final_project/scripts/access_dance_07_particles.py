"""Adaptive Particle Kernel on the existing Hex Depth feature volume.

  python access_dance_07_particles.py run
  python access_dance_07_particles.py predict --run MODEL_DIRECTORY --out NEW.csv

Five continuous sampling candidates and their softmax weights are learned from
action classification. Candidates sample the encoded feature volume through
differentiable trilinear interpolation; they are NOT ground-truth 3D poses.
One fixed comparison is performed, not a search for a favourable validation score.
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

import access_dance_04_gru as baseline
import access_dance_06_depth as depth


SCHEMA = "access_dance_adaptive_particles_v1"
KINDS = ("hex_depth_gru", "adaptive_particle_gru")
PARTICLE_CONFIG = dict(candidates=5, max_offset_cells=0.75, hidden_size=16, tile_radius=3,
                       coordinates="continuous axial q,r and depth-cell offsets around the query lattice centre",
                       objective="action cross entropy only; no 3D pose supervision")
LIMITATIONS = baseline.LIMITATIONS + [
    "One video and one fixed seed; validation is reused for checkpoint and architecture selection.",
    "Classification-trained particles are feature sampling hypotheses, not calibrated pose probabilities or verified 3D corrections.",
    "Nearest raw pose rasterization is fixed; candidate sampling coordinates and their weights are differentiable and learned.",
    "The particle model adds parameters and a one-cell receptive-field halo; this is not a parameter/compute-matched ablation.",
    "No particle filtering/resampling, molecular relationship model or motion refinement is implemented.",
    "Stop adding architectures on this single-video split after this mechanism check; move to source-separated data evaluation.",
]
NEXT_STAGE = dict(
    recommendation="Finish the current single-video mechanism check, then freeze architectures.",
    current_stage_completion=["same frozen split", "finite training and gradients", "candidate and weight updates",
                              "checkpoint reload predictions match", "candidate export and limitations recorded"],
    next_comparison_models=["gru", "hex_depth_gru", "adaptive_particle_gru"],
    next_seeds=[42, 43, 44], maximum_training_runs_after_data_is_ready=9,
    data_requirement="New independent recordings with all four actions; split by recording/person before generating intervals.",
    evaluation_rule="Set protocol before the new evaluation; keep final test recordings untouched during model selection.",
    stop_rule="If gains are unclear across unseen recordings and seeds, keep the simpler model and finish the demo/report.",
    future_modules="Relationship learning and refinement require a specific error to address and suitable labels; do not add automatically.",
)


def particle_tiles(features, lengths, feature_mean, feature_scale, grid):
    """Radius-three tiles give exact two-block context at fractional candidates.

    Offsets below one cell interpolate between encoded cells at -1,0,+1;
    their two-block receptive fields require raw cells through -3..+3.
    All valid joints retain a query, regardless of absolute XYZ coordinates.
    """
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite features.")
    n, t, width = features.shape
    if width != 72 or lengths.shape != (n,) or bool(((lengths < 1) | (lengths > t)).any()):
        raise ValueError("Invalid feature shape or sequence lengths.")
    points = features.reshape(n*t, 9, 8)
    time_valid = (torch.arange(t, device=features.device)[None] < lengths.to(features.device)[:, None]).reshape(-1)
    valid = (points[..., 7] > 0.5) & time_valid[:, None]
    frames, joints = valid.nonzero(as_tuple=True)
    xy = depth.spatial.cell_coordinates(points[..., :2], grid["pitch"], "hex")
    z = torch.floor(points[..., 2]/grid["depth_pitch"] + 0.5).long()
    coords = torch.cat((xy, z[..., None]), dim=-1)
    centers = coords[frames, joints]
    if not len(frames):
        return features.new_zeros(0, 17, 7, 7, 7), frames, joints, centers
    delta = coords[frames] - centers[:, None]
    inside = valid[frames] & (delta.abs() <= 3).all(dim=-1)
    indices = ((delta[..., 2]+3)*49 + (delta[..., 1]+3)*7 + delta[..., 0]+3).clamp(0, 342)
    normalized = ((features-feature_mean)/feature_scale).reshape_as(points)
    identity = torch.eye(9, dtype=features.dtype, device=features.device).expand(len(frames), -1, -1)
    values = torch.cat((normalized[frames], identity), dim=-1).transpose(1, 2) * inside[:, None]
    tiles = features.new_zeros(len(frames), 17, 343)
    tiles.scatter_add_(2, indices[:, None].expand_as(values), values)
    counts = features.new_zeros(len(frames), 1, 343)
    counts.scatter_add_(2, indices[:, None], inside[:, None].to(features.dtype))
    if not bool((counts[:, 0, 171] > 0).all()):
        raise ValueError("Lost a valid query joint.")
    return (tiles/counts.clamp_min(1)).reshape(-1, 17, 7, 7, 7), frames, joints, centers


def lattice_to_xyz(coordinates, grid):
    spacing = grid["pitch"] * math.sqrt(2/math.sqrt(3))
    q, r, z = coordinates.unbind(dim=-1)
    return torch.stack((spacing*(q+r/2), spacing*math.sqrt(3)*r/2, z*grid["depth_pitch"]), dim=-1)


class AdaptiveParticleKernel(nn.Module):
    def __init__(self, channels=8, candidates=5, max_offset_cells=0.75, hidden_size=16):
        super().__init__()
        if candidates != 5 or not 0 < max_offset_cells < 1:
            raise ValueError("This predeclared comparison uses five candidates with offsets below one cell.")
        self.candidates, self.max_offset_cells = candidates, max_offset_cells
        anchors = torch.tensor([[0., 0., 0.], [.25, .25, .25], [.25, -.25, -.25],
                                [-.25, .25, -.25], [-.25, -.25, .25]])
        self.base_offsets = nn.Parameter(torch.atanh(anchors/max_offset_cells))
        self.offset_mlp = nn.Sequential(nn.Linear(channels+1, hidden_size), nn.Tanh(), nn.Linear(hidden_size, candidates*3))
        self.weight_mlp = nn.Sequential(nn.Linear(channels+1, hidden_size), nn.Tanh(), nn.Linear(hidden_size, candidates))
        nn.init.normal_(self.offset_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.offset_mlp[-1].bias)

    @staticmethod
    def sample_volume(volume, offsets):
        if volume.ndim != 5 or tuple(volume.shape[-3:]) != (7, 7, 7):
            raise ValueError("Particle sampling requires a 7x7x7 encoded volume.")
        # grid_sample axes are (x=q, y=r, z=depth). With align_corners, dividing
        # offsets by radius 3 maps cell centre 3 to normalized coordinate zero.
        sample_grid = (offsets/3).reshape(len(volume), -1, 1, 1, 3)
        sampled = F.grid_sample(volume, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return sampled[..., 0, 0].transpose(1, 2)

    def forward(self, volume, visibility):
        context = torch.cat((volume[:, :, 3, 3, 3], visibility[:, None]), dim=1)
        shifts = self.offset_mlp(context).reshape(-1, self.candidates, 3)
        offsets = self.max_offset_cells*torch.tanh(self.base_offsets[None]+shifts)
        weights = torch.softmax(self.weight_mlp(context), dim=-1)
        samples = self.sample_volume(volume, offsets)
        pooled = (samples*weights[..., None]).sum(dim=1)
        return pooled, offsets, weights


class ParticleDepthGRU(depth.DepthSlicedGRU):
    def __init__(self, input_size, hidden_size, num_classes, grid_config, particle_config):
        super().__init__(input_size, hidden_size, num_classes, grid_config)
        self.particle_config = particle_config
        self.particle = AdaptiveParticleKernel(candidates=particle_config["candidates"],
                         max_offset_cells=particle_config["max_offset_cells"], hidden_size=particle_config["hidden_size"])

    def rasterize_local(self, features, lengths):
        return particle_tiles(features, lengths, self.feature_mean, self.feature_scale, self.grid_config)

    def encode_volume(self, tiles):
        first = F.relu(self.depth1(self.within_slices(tiles, self.conv1)))
        return F.relu(self.depth2(self.within_slices(first, self.conv2)))

    def query_features(self, features, lengths, limit=None):
        tiles, frames, joints, centers = self.rasterize_local(features, lengths)
        if limit is not None:
            tiles, frames, joints, centers = tiles[:limit], frames[:limit], joints[:limit], centers[:limit]
        confidence = features.reshape(-1, 9, 8)[frames, joints, 6]
        return tiles, frames, joints, centers, confidence

    def forward(self, features, lengths):
        n, t, _ = features.shape
        tiles, frames, joints, _, confidence = self.query_features(features, lengths)
        sequence = features.new_zeros(n*t, 9, 8)
        if len(tiles):
            pieces = []
            for start in range(0, len(tiles), 256):
                volume = self.encode_volume(tiles[start:start+256])
                pooled, _, _ = self.particle(volume, confidence[start:start+256])
                pieces.append(pooled)
            sequence[frames, joints] = torch.cat(pieces)
        packed = depth.pack_padded_sequence(sequence.reshape(n, t, 72), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])


def make_model(kind, config, grid, particle_config):
    if kind == "hex_depth_gru":
        return depth.DepthSlicedGRU(**config, grid_config=grid)
    if kind == "adaptive_particle_gru":
        return ParticleDepthGRU(**config, grid_config=grid, particle_config=particle_config)
    raise ValueError("Unknown model kind.")


def load_model(directory):
    saved = torch.load(Path(directory)/"checkpoint.pt", map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA:
        raise ValueError("Unsupported particle checkpoint.")
    model = make_model(saved["kind"], saved["model_config"], saved["grid_config"], saved["particle_config"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved


def particle_group(name):
    if name == "particle.base_offsets":
        return "base_candidates"
    if name.startswith("particle.offset_mlp"):
        return "conditional_candidates"
    if name.startswith("particle.weight_mlp"):
        return "mixture_weights"
    return None


def train_one(kind, directory, grid, epochs=200, patience=40, seed=42, learning_rate=0.003):
    directory = Path(directory)
    if (directory/"checkpoint.pt").exists():
        raise ValueError("Checkpoint exists; use a new directory.")
    data, manifest = baseline.load_dataset(directory)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, validation = (np.flatnonzero(data["split"]==role) for role in ("train", "validation"))
    classes = manifest["classes"]
    config = dict(input_size=72, hidden_size=32, num_classes=len(classes))
    model = make_model(kind, config, grid, PARTICLE_CONFIG)
    mean, scale = baseline.training_statistics(data["features"][train], data["lengths"][train])
    model.feature_mean.copy_(torch.from_numpy(mean)); model.feature_scale.copy_(torch.from_numpy(scale))
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    x, lengths, y = (torch.from_numpy(data[key]) for key in ("features", "lengths", "labels"))
    counts = np.bincount(data["labels"][train], minlength=len(classes))
    if not len(validation) or np.any(counts==0):
        raise ValueError("Every class needs training data; validation must be nonempty.")
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(train)/(len(classes)*counts), dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.001)
    fixed_probe = None
    with torch.no_grad():
        initial_loss = float(criterion(model(x[train], lengths[train]), y[train]))
        if kind == "adaptive_particle_gru":
            tiles, _, _, _, confidence = model.query_features(x[train], lengths[train], limit=16)
            volume = model.encode_volume(tiles).detach().clone()
            _, offsets, weights = model.particle(volume, confidence)
            fixed_probe = (volume, confidence.detach().clone(), offsets.detach().clone(), weights.detach().clone())
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history, first_gradients = [], {}
    group_gradients = {key: 0.0 for key in ("base_candidates", "conditional_candidates", "mixture_weights")}
    for epoch in range(1, epochs+1):
        model.train(); optimizer.zero_grad()
        loss = criterion(model(x[train], lengths[train]), y[train])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss.")
        loss.backward()
        for name, p in model.named_parameters():
            group = particle_group(name)
            if group:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise ValueError(f"Missing/nonfinite particle gradient: {name}")
                group_gradients[group] = max(group_gradients[group], float(p.grad.abs().max()))
                if epoch == 1:
                    first_gradients[name] = p.grad.detach().tolist() if name=="particle.base_offsets" else float(p.grad.abs().max())
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        if not math.isfinite(grad_norm):
            raise ValueError("Nonfinite gradients.")
        optimizer.step(); model.eval()
        with torch.no_grad():
            logits = model(x, lengths)
            train_loss = float(criterion(logits[train], y[train]))
            val_loss = float(F.cross_entropy(logits[validation], y[validation]))
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Nonfinite evaluation loss.")
        val_accuracy = float((logits[validation].argmax(1)==y[validation]).float().mean())
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                            train_accuracy=float((logits[train].argmax(1)==y[train]).float().mean()),
                            validation_accuracy=val_accuracy, gradient_norm=grad_norm))
        if val_loss < best_loss-1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch==1 or epoch%20==0:
            print(f"{kind:22} epoch {epoch:3}: loss {train_loss:.4f}; internal validation {val_accuracy:.0%}", flush=True)
        if stale >= patience:
            break
    last_logits = logits.detach().numpy().copy()
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        reference = model(x, lengths)
        selected_loss = float(criterion(reference[train], y[train]))
    if history[-1]["train_loss"] >= initial_loss:
        raise ValueError("Training did not reduce loss.")
    learning = None
    if fixed_probe is not None:
        changes = {key: 0.0 for key in group_gradients}
        parameter_changes = {}
        for name, p in model.named_parameters():
            group = particle_group(name)
            if group:
                change = float((p.detach()-initial[name]).abs().max())
                changes[group] = max(changes[group], change)
                parameter_changes[name] = change
        volume, confidence, before_offsets, before_weights = fixed_probe
        with torch.no_grad():
            _, after_offsets, after_weights = model.particle(volume, confidence)
        offset_change = float((after_offsets-before_offsets).abs().max())
        weight_change = float((after_weights-before_weights).abs().max())
        if (not all(value>0 for value in group_gradients.values()) or not all(value>0 for value in changes.values())
                or min(offset_change, weight_change)<=1e-10):
            raise ValueError("Candidate coordinates and weights did not both learn.")
        learning = dict(definition="classification-trained adaptive feature sampling, not verified 3D refinement",
                        particle_config=PARTICLE_CONFIG, maximum_loss_gradient_by_group=group_gradients,
                        first_epoch_particle_gradients=first_gradients, selected_parameter_change_by_group=changes,
                        selected_parameter_changes=parameter_changes,
                        selected_base_candidate_parameter_changes=(model.particle.base_offsets.detach()-initial["particle.base_offsets"]).tolist(),
                        fixed_initial_training_volume_probe=dict(queries=len(volume), backbone_inputs_held_constant=True,
                            candidate_offset_maximum_change_cells=offset_change, softmax_weight_maximum_change=weight_change,
                            initial_offsets_cells=before_offsets.tolist(), selected_offsets_cells=after_offsets.tolist(),
                            initial_weights=before_weights.tolist(), selected_weights=after_weights.tolist()),
                        both_candidates_and_weights_learning_confirmed=True, no_3d_pose_accuracy_claim=True)
        baseline.write_json(directory/"particle_learning.json", learning)
    saved = dict(schema=SCHEMA, kind=kind, model_config=config, grid_config=grid, particle_config=PARTICLE_CONFIG,
                 state_dict=model.state_dict(), classes=classes, feature_config=manifest["feature_config"],
                 dataset_sha256=manifest["dataset_sha256"], seed=seed, best_epoch=best_epoch,
                 training_clip_ids=[manifest["segments"][i]["clip_id"] for i in train],
                 validation_clip_ids=[manifest["segments"][i]["clip_id"] for i in validation])
    torch.save(saved, directory/"checkpoint.pt")
    restored, _ = load_model(directory)
    with torch.no_grad():
        reloaded = restored(x, lengths)
    torch.testing.assert_close(reference, reloaded, rtol=1e-6, atol=1e-6)
    report = dict(schema=SCHEMA, kind=kind, seed=seed, device="cpu", model_config=config,
                  torch_version=str(torch.__version__), numpy_version=str(np.__version__), python_version=sys.version.split()[0],
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  particle_parameter_count=sum(p.numel() for name,p in model.named_parameters() if name.startswith("particle.")),
                  requested_epochs=epochs, completed_epochs=len(history), best_epoch=best_epoch, patience=patience,
                  learning_rate=learning_rate, weight_decay=0.001, initial_training_loss=initial_loss,
                  selected_training_loss=selected_loss, last_epoch_training_loss=history[-1]["train_loss"],
                  train=baseline.metrics(data["labels"][train], reference[train].numpy(), classes),
                  validation=baseline.metrics(data["labels"][validation], reference[validation].numpy(), classes),
                  last_epoch_train=baseline.metrics(data["labels"][train], last_logits[train], classes),
                  last_epoch_validation=baseline.metrics(data["labels"][validation], last_logits[validation], classes),
                  checkpoint_reload_maximum_logit_error=float((reference-reloaded).abs().max()),
                  normalization_fit_clip_ids=saved["training_clip_ids"], grid_extent_fit_clip_ids=[],
                  candidate_probe_fit_clip_ids=saved["training_clip_ids"] if learning else [],
                  candidate_and_weight_learning_confirmed=learning is not None, dataset_sha256=manifest["dataset_sha256"],
                  checkpoint_selection="lowest unweighted validation cross entropy", independent_test_set=False, limitations=LIMITATIONS)
    baseline.write_json(directory/"training_report.json", report)
    with (directory/"training_history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    predict(directory, directory/"predictions.csv")
    if kind=="adaptive_particle_gru":
        export_particles(directory, directory/"particles.csv")
    return report


def predict(directory, out):
    directory, out = Path(directory), Path(out)
    if out.exists():
        raise ValueError("Prediction output already exists.")
    torch.set_num_threads(1)
    data, manifest = baseline.load_dataset(directory)
    model, saved = load_model(directory)
    if (saved["dataset_sha256"]!=manifest["dataset_sha256"] or saved["classes"]!=manifest["classes"]
            or saved["feature_config"]!=manifest["feature_config"]):
        raise ValueError("Checkpoint and dataset do not match.")
    with torch.no_grad():
        scores=torch.softmax(model(torch.from_numpy(data["features"]),torch.from_numpy(data["lengths"])),dim=1).numpy()
    rows=[]
    for segment, probabilities in zip(manifest["segments"], scores):
        guess=saved["classes"][int(probabilities.argmax())]
        row=dict(model=saved["kind"],clip_id=segment["clip_id"],source_id=segment["source_id"],split=segment["split"],
                 annotation=segment["label"],prediction=guess,correct=guess==segment["label"],softmax_score=float(probabilities.max()))
        row.update({f"score_{name}":float(score) for name,score in zip(saved["classes"],probabilities)})
        rows.append(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f"Reloaded {saved['kind']}: predicted {len(rows)} intervals -> {out.name}",flush=True)
    return rows


def export_particles(directory, out):
    directory, out=Path(directory),Path(out)
    if out.exists():
        raise ValueError("Particle output already exists.")
    data,manifest=baseline.load_dataset(directory)
    model,saved=load_model(directory)
    if not isinstance(model,ParticleDepthGRU):
        raise ValueError("This checkpoint has no particle kernel.")
    features,lengths=torch.from_numpy(data["features"]),torch.from_numpy(data["lengths"])
    fields=["clip_id","split","clip_frame","landmark","particle","visibility","observed_x_width","observed_y_width","observed_z_width",
            "offset_q_cells","offset_r_cells","offset_z_cells","candidate_x_width","candidate_y_width","candidate_z_width","weight"]
    rows_written=0
    mass_error=0.0
    with torch.no_grad(),out.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(fields)
        tiles,frames,joints,centers,confidence=model.query_features(features,lengths)
        for start in range(0,len(tiles),256):
            stop=min(start+256,len(tiles))
            _,offsets,weights=model.particle(model.encode_volume(tiles[start:stop]),confidence[start:stop])
            candidates=lattice_to_xyz(centers[start:stop,None].to(offsets.dtype)+offsets,saved["grid_config"])
            mass_error=max(mass_error,float((weights.sum(1)-1).abs().max()))
            for i in range(stop-start):
                frame=int(frames[start+i]);sample,time=divmod(frame,features.shape[1]);joint=int(joints[start+i])
                segment=manifest["segments"][sample]
                observed=data["features"][sample,time].reshape(9,8)[joint,:3]
                for k in range(model.particle.candidates):
                    writer.writerow([segment["clip_id"],segment["split"],segment["start_frame"]+time,baseline.JOINTS[joint],k,
                        float(confidence[start+i]),*map(float,observed),*offsets[i,k].tolist(),*candidates[i,k].tolist(),float(weights[i,k])])
                    rows_written+=1
    stats=dict(valid_joint_queries=len(frames),candidates_per_query=model.particle.candidates,exported_rows=rows_written,
               maximum_weight_sum_error=mass_error,omitted_outside_grid=0,
               candidate_coordinates="shoulder-relative lattice sampling positions; not predicted anatomical ground truth")
    baseline.write_json(directory/"particle_export.json",stats)
    return stats


def write_comparison(out,reports,manifest,coverage):
    rows,predictions=[],[]
    for kind,report in zip(KINDS,reports):
        rows.append(dict(model=kind,parameters=report["parameter_count"],particle_parameters=report["particle_parameter_count"],
            best_epoch=report["best_epoch"],train_correct=report["train"]["correct"],train_samples=report["train"]["samples"],
            validation_correct=report["validation"]["correct"],validation_samples=report["validation"]["samples"],
            validation_accuracy=report["validation"]["accuracy"],validation_macro_f1=report["validation"]["macro_f1"]))
        with (out/kind/"predictions.csv").open(encoding="utf-8-sig",newline="") as stream:
            predictions.extend(csv.DictReader(stream))
    for filename,records in (("comparison.csv",rows),("predictions_all_models.csv",predictions)):
        with (out/filename).open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    baseline.write_json(out/"comparison.json",dict(schema=SCHEMA,dataset_sha256=manifest["dataset_sha256"],
        frozen_segments=manifest["segments"],comparison=rows,coverage=coverage,particle_config=PARTICLE_CONFIG,
        next_stage=NEXT_STAGE,independent_test_set=False,limitations=LIMITATIONS))
    baseline.write_json(out/"next_stage.json",NEXT_STAGE)
    table="".join(f"<tr><td>{html.escape(r['model'])}</td><td>{r['parameters']:,}</td><td>{r['best_epoch']}</td>"
        f"<td>{r['train_correct']}/{r['train_samples']}</td><td>{r['validation_correct']}/{r['validation_samples']} ({r['validation_accuracy']:.0%})</td>"
        f"<td>{r['validation_macro_f1']:.3f}</td></tr>" for r in rows)
    learning=baseline.read_json(out/"adaptive_particle_gru/particle_learning.json")
    probe=learning["fixed_initial_training_volume_probe"]
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>ACCESS DANCE Adaptive Particle 비교</title>
<style>body{{font:16px/1.75 system-ui,sans-serif;max-width:1100px;margin:36px auto;padding:0 24px;color:#243b4b}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{border:1px solid #d4dde3;padding:9px;text-align:left}}th{{background:#edf4f7}}strong{{color:#98351d}}a{{color:#086b90}}</style>
<h1>ACCESS DANCE · Adaptive Particle Kernel</h1><p>같은 관절 데이터, 학습 9구간·검증 4구간을 고정해 두 모델을 다시 학습했습니다. Seed {reports[0]['seed']}.
검증 손실이 최소인 저장 모델의 결과입니다. 이번 실행은 사전에 정한 설정의 비교이며 점수를 올리기 위한 반복 탐색이 아닙니다.</p>
<table><tr><th>모델</th><th>파라미터</th><th>선택 epoch</th><th>학습 정답</th><th>내부 검증 정답</th><th>검증 macro-F1</th></tr>{table}</table>
<h2>실제로 학습되는 부분</h2><p>관절마다 5개 후보의 연속적인 q·r·깊이 위치를 예측하고, 문맥 특징과 visibility를 받아 softmax 가중치를 구합니다.
3차원 특징 볼륨을 미분 가능한 보간으로 샘플링하므로 분류 손실이 후보 위치와 가중치까지 전달됩니다.
두 Hex Depth 블록과 GRU는 기존 모델과 같은 구조입니다. 입자 보간에 필요한 추가 한 셀을 포함한 7×7×7 국소 격자를 사용하며 관절을 격자 밖으로 제외하지 않습니다.</p>
<p>백본 특징을 초기 상태로 고정한 {probe['queries']}개 학습 관절에서도, 학습된 입자 모듈만 바꾸었을 때 후보 위치 최대 변화는
{probe['candidate_offset_maximum_change_cells']:.6f} 셀, 가중치 최대 변화는 {probe['softmax_weight_maximum_change']:.6f}였습니다.
기본 후보·조건부 후보·가중치 세 그룹의 손실 기울기와 파라미터 갱신을 각각 기록했습니다.</p>
<p><strong>이 후보는 특징을 읽는 위치이며, 실제 관절의 정답 후보 확률이나 3D 보정 정확도를 뜻하지 않습니다.</strong>
입자 필터의 재샘플링·분자 관계 학습·정답 모션 복원은 포함하지 않습니다. 파라미터와 연산량이 추가된 비교입니다.</p>
<h2>어디까지 시도할지</h2><p>현재 단일 영상에서는 이번 작동 확인을 끝으로 구조 추가를 멈추는 것을 권합니다.
이미 여러 구조를 같은 검증 4구간으로 비교했으므로 점수가 올라가도 일반화의 근거가 약합니다.
교수님 과제의 필수 요구사항이 따로 없다면, 다음 단계는 모델 추가보다 독립 영상과 평가 분리를 준비하는 것입니다.</p>
<ol><li>후보·가중치 학습, 저장·재로딩, 관절 보존, 재현 가능한 실행까지 확인하면 현재 구현 단계를 완료합니다.</li>
<li>새 영상에서 네 행동을 라벨링하고 원천 영상·수행자 단위로 학습/검증/최종 평가를 분리합니다.</li>
<li>다음 비교는 GRU·Hex Depth·Particle 세 모델과 seed 42·43·44로 제한합니다. 최대 9회 학습을 하나의 고정 실험으로 수행합니다.</li>
<li>새 영상과 seed에서 개선이 불분명하면 간단한 모델을 선택하고 예측 데모·보고서를 마무리합니다. 관계 학습·보정은 구체적인 오류와 적절한 정답이 확보됐을 때 별도 단계로 진행합니다.</li></ol>
<p>이는 프로젝트 범위를 정하기 위한 제안이며 충분한 표본 수나 통계적 유의성을 보장하는 규칙은 아닙니다.
단일 영상 검증은 모델 선택에도 사용되었고 독립 테스트가 아닙니다. 클래스당 한 구간이라 정답 하나에 정확도가 25%p 달라집니다.</p>
<p>평가 분리 참고: <a href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html">scikit-learn 공식 모델 선택 편향 설명</a></p>
<p><a href="comparison.csv">비교 CSV</a> · <a href="predictions_all_models.csv">구간별 예측</a> · <a href="adaptive_particle_gru/particles.csv">후보 위치·가중치</a> · <a href="adaptive_particle_gru/particle_learning.json">실제 학습 검증</a> · <a href="next_stage.json">다음 단계와 종료 기준</a></p></html>"""
    (out/"comparison.html").write_text(page,encoding="utf-8")
    return rows


def run_comparison(dataset,out,epochs=200,patience=40,seed=42,learning_rate=0.003):
    if min(epochs,patience)<1 or not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("Training settings must be positive.")
    dataset,out=Path(dataset).resolve(),Path(out).resolve()
    if out.exists():
        raise ValueError("Choose a new output directory.")
    data,manifest=baseline.load_dataset(dataset)
    for entry in manifest["provenance"].values():
        if baseline.sha256(entry["path"])!=entry["sha256"]:
            raise ValueError("Dataset provenance changed; rebuild explicitly before comparing.")
    train,validation=(np.flatnonzero(data["split"]==role) for role in ("train","validation"))
    if not len(train) or not len(validation):
        raise ValueError("Training and validation are required.")
    for i in train:
        for j in validation:
            a,b=manifest["segments"][i],manifest["segments"][j]
            if a["source_id"]==b["source_id"] and max(a["start_frame"],b["start_frame"])<min(a["stop_frame_exclusive"],b["stop_frame_exclusive"]):
                raise ValueError("Overlapping training/validation frames.")
    torch.set_num_threads(1)
    grid=depth.lattice_config()
    out.mkdir(parents=True)
    coverage={}
    for role,indices in (("train",train),("validation",validation)):
        x,lens=torch.from_numpy(data["features"][indices]),torch.from_numpy(data["lengths"][indices])
        expected=sum(int((data["features"][i,:int(data["lengths"][i])].reshape(-1,9,8)[...,7]>.5).sum()) for i in indices)
        _,frames,_,_=particle_tiles(x,lens,torch.zeros(72),torch.ones(72),grid)
        if len(frames)!=expected:
            raise ValueError("Particle rasterization omitted valid joints.")
        coverage[role]=dict(valid_joint_observations=expected,retained_valid_observations=len(frames),omitted_outside_grid=0)
    baseline.write_json(out/"coverage.json",coverage)
    reports=[]
    for kind in KINDS:
        directory=out/kind;directory.mkdir()
        for filename in ("dataset.npz","dataset.json"):
            shutil.copyfile(dataset/filename,directory/filename)
        reports.append(train_one(kind,directory,grid,epochs,patience,seed,learning_rate))
    rows=write_comparison(out,reports,manifest,coverage)
    print(json.dumps(rows,indent=2),flush=True)
    print("STOP: fixed comparison complete. No further architecture/seed search on these four validation intervals.")
    return rows


def main(argv=None):
    root=Path(__file__).resolve().parent.parent
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    modes=parser.add_subparsers(dest="command",required=True)
    run=modes.add_parser("run")
    run.add_argument("--dataset",type=Path,default=root/"data/output/ACCESS_DANCE_GRU/20261130_baseline_seed42")
    run.add_argument("--out",type=Path)
    run.add_argument("--epochs",type=int,default=200);run.add_argument("--patience",type=int,default=40)
    run.add_argument("--seed",type=int,default=42);run.add_argument("--learning-rate",type=float,default=0.003)
    mode=modes.add_parser("predict");mode.add_argument("--run",type=Path,required=True);mode.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if args.command=="predict":
            predict(args.run,args.out)
        else:
            out=args.out or root/"data/output/ACCESS_DANCE_PARTICLES"/(datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:6])
            print(f"Output: {out.resolve()}",flush=True)
            run_comparison(args.dataset,out,args.epochs,args.patience,args.seed,args.learning_rate)
    except (ValueError,KeyError,FileNotFoundError) as error:
        parser.error(str(error))
    return 0


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8",errors="backslashreplace")
    sys.exit(main())
