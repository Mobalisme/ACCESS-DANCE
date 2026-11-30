"""Recheck the old depth checkpoint and distinguish proposal from selection quality."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from model_v2 import CandidateBank, HPMV2, STRATEGIES
from hpm_data import synthetic_sequences
from hpm_model import HPMNet, JOINTS

CLASSES = [3, 4, 5, 6, 7, 8]


def synthetic(count, seed, stress):
    return synthetic_sequences(count, seed, "stress" if stress else "test", stress=stress)


def quality(noisy, truth, xyz, scores, valid, predicted, evaluation):
    delta = (xyz[..., 2] - truth.unsqueeze(-1)).abs()
    oracle = delta.min(-1).values
    active_oracle = delta.masked_fill(~valid, 1e4).min(-1).values
    best = delta.masked_fill(~valid, 1e4).argmin(-1)
    sorted_indices = scores.masked_fill(~valid, -1e4).argsort(-1, descending=True)
    best_rank = (sorted_indices == best[..., None]).int().argmax(-1) + 1
    chosen = xyz[..., 2].gather(-1, sorted_indices[..., :1]).squeeze(-1)
    select = evaluation & valid.any(-1)
    decisive = select & (truth.abs() >= .05)
    def mean(v, where):
        return float(v[where].float().mean()) if where.any() else None

    return dict(
        joints=int(select.sum()), depth_unit="assumed cm (shoulder width 31 cm)",
        raw_mae_cm=mean(31 * (noisy-truth).abs(), select),
        candidate_bank_oracle_mae_cm=mean(31 * oracle, select),
        active_candidate_oracle_mae_cm=mean(31 * active_oracle, select),
        selected_top1_mae_cm=mean(31 * (chosen-truth).abs(), select),
        mixture_mae_cm=mean(31 * (predicted-truth).abs(), select),
        candidate_coverage_within_5cm=mean(active_oracle <= 5/31, select),
        nearest_candidate_mean_rank=mean(best_rank, select),
        nearest_candidate_at_rank_1=mean(best_rank == 1, select),
        sign_samples=int(decisive.sum()),
        raw_sign_accuracy=mean(noisy.sign() == truth.sign(), decisive),
        top1_sign_accuracy=mean(chosen.sign() == truth.sign(), decisive),
        mixture_sign_accuracy=mean(predicted.sign() == truth.sign(), decisive),
    )


def depth_loss(bank, target):
    error = (bank["xyz"] - target[..., None, :]).abs()
    nearest = error[..., 2].detach().argmin(-1)
    depth = F.smooth_l1_loss(bank["refined"], target, beta=.15)
    ranking = F.cross_entropy(bank["logits"].flatten(0, -2), nearest.flatten())
    coverage = error[..., 2].min(-1).values.mean()
    return 2*depth + .15*ranking + .25*coverage


def train_bank(strategy, train):
    torch.manual_seed(42)
    bank = CandidateBank(strategy)
    optim = torch.optim.AdamW(bank.parameters(), lr=.004)
    for _ in range(18):
        for ids in torch.randperm(len(train["pose"])).split(12):
            out = bank(train["pose"][ids], train["confidence"][ids])
            optim.zero_grad()
            depth_loss(out, train["target"][ids]).backward()
            optim.step()
    return bank


def input_sequence(data):
    indices = torch.linspace(0, data["pose"].size(1)-1, 6).round().long()
    x = torch.zeros(len(data["pose"]), len(indices), 33, 4)
    x[:, :, JOINTS, :3] = data["pose"][:, indices]
    x[:, :, JOINTS, 3] = data["confidence"][:, indices]
    return x, data["target"][:, indices], data["stress_mask"][:, indices]


def actions(bank, train, tests):
    x, target, _ = input_sequence(train)
    y = torch.tensor(CLASSES)[train["label"]]
    active = torch.tensor([i not in CLASSES for i in range(12)])
    result = {}
    for method in ("A_no_depth", "B_frozen", "C_partial_finetune", "D_joint_depth_action"):
        torch.manual_seed(42)
        model = HPMV2(strategy=None if method.startswith("A") else "directional")
        if method.startswith(("B", "C")):
            model.b.bank.load_state_dict(bank.state_dict())
            for name, p in model.b.bank.named_parameters():
                p.requires_grad_(method.startswith("C") and name.startswith("scorer.4."))
        optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.004)
        frozen_before = [p.detach().clone() for p in model.b.bank.parameters()] if method.startswith("B") else []
        for _ in range(14):
            for ids in torch.randperm(len(x)).split(12):
                pred, trace = model(x[ids], inspect=method.startswith("D"))
                loss = F.cross_entropy(pred.masked_fill(active, -1e4), y[ids])
                if method.startswith("D"):
                    loss = loss + depth_loss(trace["candidates"], target[ids])
                optim.zero_grad()
                loss.backward()
                optim.step()
        if frozen_before:
            assert all(torch.equal(a, b) for a,b in zip(frozen_before, model.b.bank.parameters()))
        model.eval()
        result[method] = {}
        with torch.no_grad():
            for split, data in tests.items():
                t, truth, stress = input_sequence(data)
                logits, trace = model(t, inspect=True)
                true_y = torch.tensor(CLASSES)[data["label"]]
                pred = logits.masked_fill(active, -1e4).argmax(-1)
                mask = stress if split == "stress" else torch.ones_like(stress)
                error = (trace["refined"][...,2] - truth[...,2]).abs()
                result[method][split] = dict(action_accuracy=float((pred == true_y).float().mean()),
                                              test_sequences=len(t), z_mae_cm=float(error[mask].mean()*31),
                                              z_samples=int(mask.sum()))
    return result


def run(out, legacy_checkpoint):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    standard_train, stress_train = synthetic(72, 519, False), synthetic(72, 520, True)
    train = {key: torch.cat([standard_train[key], stress_train[key]]) for key in standard_train}
    tests = {"standard": synthetic(36, 911, False), "stress": synthetic(36, 911, True)}
    ckpt = torch.load(legacy_checkpoint, map_location="cpu", weights_only=True)
    model = HPMNet("G")
    model.load_state_dict(ckpt["weights"])
    model.eval()
    report = dict(legacy_replay={}, strategies={}, depth_unit="cm assuming 31 cm shoulder width",
                  stress="Known synthetic wrist corruption frames only; no real-video depth ground truth.")
    with torch.no_grad():
        for split, data in tests.items():
            values = [model({k: v[ids] for k,v in data.items()}, inspect=True)
                      for ids in torch.arange(len(data["label"])).split(6)]
            particles = [v["particles"] for v in values]
            cat = lambda key: torch.cat([p[key] for p in particles])
            report["legacy_replay"][split] = quality(
                data["pose"][...,2], data["target"][...,2], cat("xyz"),
                torch.cat([v["particle_weight"] for v in values]), cat("mask"),
                torch.cat([v["pose"][...,2] for v in values]),
                data["stress_mask"] if split == "stress" else torch.ones_like(data["stress_mask"]))
    for strategy in STRATEGIES:
        bank = train_bank(strategy, train)
        torch.save(bank.state_dict(), out / f"depth_{strategy}.pt")
        report["strategies"][strategy] = {}
        with torch.no_grad():
            for key, data in tests.items():
                p = bank(data["pose"], data["confidence"])
                mask = data["stress_mask"] if key == "stress" else torch.ones_like(data["stress_mask"])
                report["strategies"][strategy][key] = quality(
                    data["pose"][...,2], data["target"][...,2], p["xyz"], p["logits"], p["valid"],
                    p["refined"][...,2], mask)
        print("Synthetic proposal", strategy, flush=True)
    bank = CandidateBank("directional")
    bank.load_state_dict(torch.load(out / "depth_directional.pt", weights_only=True))
    report["depth_action_objectives"] = actions(bank, train, tests)
    (out / "depth_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Synthetic depth and action metrics written", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("legacy_checkpoint", type=Path)
    args = cli.parse_args()
    run(args.out, args.legacy_checkpoint)
