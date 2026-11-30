"""Render the logged tensors and confusion matrices for the experiment."""
import argparse
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import RegularPolygon
import numpy as np

from hpm_model import EDGES


def skeleton(ax, pose, confidence, color, label):
    valid = confidence >= .5
    # Use the measured vertical axis as the 3D plot's vertical direction.
    pose = pose[:, [0, 2, 1]]
    for a, b in EDGES:
        if valid[a] and valid[b]:
            ax.plot(*pose[[a, b]].T, color=color, linewidth=1.8)
    if valid.any():
        ax.scatter(*pose[valid].T, s=14, color=color, label=label)


def atlas(output, item, labels, supported):
    key, step = item["segment_id"], item["time_index"]
    with np.load(output / item["trace"], allow_pickle=False) as data:
        x = data["input_xyz"][0, step]
        conf = data["confidence"][0, step]
        refined = data["refined_xyz"][0, step]
        cloud = data["particle_xyz"][0, step]
        weight = data["particle_weight"][0, step]
        mask = data["particle_mask"][0, step]
        cell = data["cell_xy"]
        features = data["feature_map"][0, step]
        occupancy = data["occupied"][0, step]
        z = data["depth_centers"]
        edge_ids = data["relation_edges"]
        relation = data["relation_weight"][0, step]
        logits = data["logits"]
    assert np.isfinite(logits).all()
    assert np.allclose(weight.sum(-1), conf >= .5, atol=1e-5)
    assert int(supported[np.argmax(logits[supported])]) == labels.index(item["predicted"])
    fig = plt.figure(figsize=(15, 9), layout="constrained")
    fig.suptitle(f"{key}  |  clip frame {item['frame']}  |  held-out group {item['group']}",
                 fontsize=16, fontweight="bold")
    for n, name, title in [(1, "source", "1. Source frame"), (2, "overlay", "2. Image-plane landmarks")]:
        ax = fig.add_subplot(2, 4, n)
        ax.imshow(plt.imread(output / f"{key}_{name}.jpg"))
        ax.set_title(title)
        ax.axis("off")
    bounds = [(-2, 2), (-2, 2), (-2, 1.5)]
    ax = fig.add_subplot(2, 4, 3, projection="3d")
    skeleton(ax, x, conf, "#246a96", "MediaPipe input")
    skeleton(ax, refined, conf, "#d87c20", "HPM weighted estimate")
    ax.set_title("3. 3D skeleton")
    ax.legend(fontsize=7, loc="upper left")
    ax = fig.add_subplot(2, 4, 4)
    # Visualize the slice with the highest measured summed activation.
    magnitude = np.linalg.norm(features, axis=-1)
    layer = int(np.argmax(magnitude.sum(-1)))
    spacing = np.linalg.norm(cell[1] - cell[0])
    patches = [
        RegularPolygon((float(a), float(b)), 6, radius=spacing/np.sqrt(3), orientation=0)
        for a, b in cell
    ]
    pc = PatchCollection(patches, cmap="viridis", edgecolor="#9aa6ad", linewidth=.6)
    pc.set_array(np.ma.masked_where(~occupancy[layer], magnitude[layer]))
    pc.set_clim(0, max(float(magnitude[layer].max()), 1e-6))
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(f"4. Hex feature activation (L2)\nZ slice {z[layer]:+.1f}")
    fig.colorbar(pc, ax=ax, shrink=.6)
    ax = fig.add_subplot(2, 4, 5, projection="3d")
    skeleton(ax, refined, conf, "#16445d", "HPM")
    selected = cloud[mask]
    if len(selected):
        pc = ax.scatter(*selected[:, [0, 2, 1]].T, c=weight[mask], s=12 + 100*weight[mask],
                        cmap="magma", vmin=0, vmax=1)
        fig.colorbar(pc, ax=ax, shrink=.54)
    ax.set_title("5. Particle distribution\nColor shows particle weight")
    ax = fig.add_subplot(2, 4, 6, projection="3d")
    seen = set()
    edges = []
    for e, (target, source, shift, typ) in enumerate(edge_ids):
        if shift != 0 or conf[target] < .5 or conf[source] < .5:
            continue
        # Width represents actual attention mass per viable target particle.
        mass = float(relation[e][mask[target]].sum(-1).mean())
        if mass > 0:
            edges.append((int(target), int(source), int(typ), mass))
    all_mass = {(a,b): mass for a,b,_,mass in edges}
    for a, b, typ, mass in edges:
        pair = tuple(sorted((a, b)))
        if pair in seen:
            continue
        seen.add(pair)
        mass = (mass + all_mass.get((b,a), mass)) / 2
        ax.plot(*refined[[a,b]][:, [0, 2, 1]].T, color=("#a85b25" if typ == 0 else "#9458a1"),
                linewidth=0.7+5*mass, alpha=.9)
    ax.scatter(*refined[conf >= .5][:, [0, 2, 1]].T, s=18, color="#223346")
    ax.set_title("6. Molecular relationships\nSame-frame learned edges")
    ax = fig.add_subplot(2, 4, (7,8))
    score = np.exp(logits[supported] - np.max(logits[supported]))
    score /= score.sum()
    order = np.argsort(score)[-5:]
    ax.barh([labels[supported[i]] for i in order], score[order], color="#31799c")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Softmax over supported classes (not calibrated)")
    ax.set_title(f"7. Segment prediction\n{item['actual']} → {item['predicted']}")
    for ax in fig.axes:
        if ax.name == "3d":
            ax.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2],
                   xlabel="X", ylabel="Z depth")
            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
            ax.set_zticks([-2, 0, 1])
            ax.tick_params(labelsize=8, pad=1)
            ax.view_init(elev=16, azim=-62)
    name = f"{key}_trace.png"
    fig.savefig(output / name, dpi=140)
    plt.close(fig)
    return name


def confusion(output, report):
    keys = ["A_baseline_mlp__plain", "I_hpm_gru__plain", "I_hpm_gru__mirror"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), layout="constrained")
    for title, key, ax in zip(["Baseline MLP", "HPM + GRU", "HPM + GRU / mirrored training"], keys, axes):
        matrix = np.array(report["runs"][key]["confusion_true_rows"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=10)
        for idx, value in np.ndenumerate(matrix):
            if value:
                ax.text(idx[1], idx[0], str(value), ha="center", va="center",
                        color="white" if value >= 6 else "#142233")
        ax.set(title=title, xlabel="Predicted study ID", ylabel="True study ID",
               xticks=range(12), yticks=range(12))
        ax.set_xticklabels([f"{i:02d}" for i in range(12)])
        ax.set_yticklabels([f"{i:02d} ({n})" for i,n in enumerate(matrix.sum(1))])
    fig.savefig(output / "confusion.png", dpi=155)
    plt.close(fig)


def render(output):
    report = json.loads((output / "results.json").read_text(encoding="utf-8"))
    picks = json.loads((output / "visual_selection.json").read_text(encoding="utf-8"))
    labels = report["labels"]
    displacement = []
    for item in report["traces"]:
        with np.load(output / item["trace"], allow_pickle=False) as data:
            active = data["confidence"] >= .5
            displacement.extend((data["refined_xyz"] - data["input_xyz"])[active])
    median_dz = float(np.median(np.asarray(displacement)[:, 2]))
    supported = np.array([i for i in range(len(labels)) if i not in report["unsupported_study_ids"]])
    visuals = [(item, atlas(output, item, labels, supported)) for item in picks]
    confusion(output, report)
    runs = report["runs"]
    model_rows = []
    for key in (k.removesuffix("__plain") for k in runs if k.endswith("__plain")):
        cols = []
        for condition in ("plain", "mirror"):
            r = runs[f"{key}__{condition}"]
            cols.append(f"<td>{r['correct']}/{r['total']} · {r['accuracy']:.1%}</td><td>{r['macro_f1']:.3f}</td>")
        model_rows.append(f"<tr><th>{escape(key.replace('_', ' '))}</th>{''.join(cols)}</tr>")
    class_rows = []
    for label, row in zip(labels, runs["I_hpm_gru__plain"]["per_class"]):
        scores = "".join(f"<td>{row[k]:.3f}</td>" if row[k] is not None else "<td>—</td>"
                         for k in ("precision", "recall", "f1"))
        class_rows.append(f"<tr><th>{row['study_id']} {escape(label)}</th><td>{row['support']}</td>{scores}</tr>")
    figures = "".join(
        f'<figure><a href="{image}"><img src="{image}" alt="{escape(item["actual"])} 모델 출력"></a>'
        f'<figcaption>{escape(item["actual"])} · {item["segment_id"]} · 프레임 {item["frame"]} · '
        f'{escape(item["predicted"])} 예측 · <a href="{item["trace"]}">순전파 텐서</a> · '
        f'<a href="../../../data/raw_videos/seated_choreo.mp4#t={item["frame"]/29.692:.3f}">영상에서 보기</a></figcaption></figure>'
        for item, image in visuals
    )
    (output / "START_HERE.html").write_text(f"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ACCESS DANCE HPM-Net 실험</title>
<style>body{{font:16px/1.65 "Malgun Gothic",sans-serif;color:#182a36;max-width:1200px;margin:36px auto;padding:0 20px}}
table{{border-collapse:collapse}}td,th{{padding:7px 12px;border-bottom:1px solid #ccd8df;text-align:left}}
a{{color:#09649d}}img{{max-width:100%;height:auto}}figure{{margin:28px 0}}</style>
<h1>ACCESS DANCE HPM-Net 실험</h1>
<p>v3의 49구간·11개 안무 시간대에서 한 묶음씩 제외했습니다. 12개 연구 ID를 유지하고 학습 예시가 없는 05·07·11은 점수 계산에서 보류했습니다. 모든 모델은 같은 관절 원본을 사용했습니다. 교수님 MLP의 층 크기와 30×99 입력 폭을 재현한 기준선 A도 같은 구간과 어깨 중심 정규화를 사용했습니다.</p>
<p>좌우 반전은 학습에서 관절 ID를 맞바꾸고 X 부호를 반대로 바꿨습니다. 동일한 시드·{report['epochs']}회 학습·업데이트 수를 유지했고 검증에서 반전을 적용하지 않았습니다. 단일 녹화에서 얻은 개발 검증 결과입니다. J는 원래 관절과 관계 특징을 분류기에 직접 남기고 입자의 보정 폭을 제한한 후속 실험입니다. J는 같은 자료의 오류 분석 이후 추가했으므로 독립 영상에서 다시 확인해야 합니다.</p>
<table><thead><tr><th>모델</th><th>기본 정확도</th><th>Macro F1</th><th>반전 정확도</th><th>Macro F1</th></tr></thead>
<tbody>{''.join(model_rows)}</tbody></table>
<p><a href="results.json">모든 혼동행렬과 학습 증거</a> · <a href="predictions.csv">구간별 예측</a> · <a href="class_metrics.csv">모든 모델의 클래스별 지표</a></p>
<h2>HPM-Net + GRU (반전 없음)</h2>
<table><thead><tr><th>라벨</th><th>평가 구간</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
<tbody>{''.join(class_rows)}</tbody></table>
<img src="confusion.png" alt="Baseline MLP와 HPM-Net의 혼동행렬">
<h2>동일 프레임의 모델 출력</h2>
<p>2D는 v3의 별도 영상 평면 재추출입니다. 3D와 Hex 이후 단계는 검증 묶음을 제외하고 학습한 HPM의 실제 출력입니다. 3D 그림의 위쪽 축은 Y이며 좌표는 어깨 너비 단위입니다. Hex는 표시된 Z 층의 활성값 L2 크기입니다. Molecular 그림의 선은 현재 프레임의 실제 관계 강도입니다. 시간 관계는 원본 텐서에 들어 있습니다. 마지막 라벨은 전체 구간 예측입니다.</p>
{figures}
<h2>관절 좌표 진단</h2>
<p><a href="geometry_by_frame.csv">프레임별 벡터·각도·가시성</a> · <a href="geometry_summary.json">구간별 요약</a></p>
<p>Forward Reach의 V3_13과 Arm Cross의 V3_12는 가시성 0.5 기준을 통과한 팔 연결이 각각 0/10, 0/8 프레임이었습니다. V3_44의 손목 깊이에는 구간 중간값 변화가 있지만 순수한 전진으로 끝나지 않았습니다. V3_43에서는 유효한 세계 좌표의 XY 투영에서 팔뚝이 5프레임 교차했지만 두 손목이 동시에 몸 중심선 반대편으로 넘어간 경우는 검출되지 않았습니다. 이 차이는 단일 조건으로 교차를 판정하기 어렵다는 근거입니다.</p>
<p>기울기·어깨선 방향의 어깨 중심 정규화 전후 차이는 10⁻¹³도 미만이었습니다. 좌표 이동과 양의 등방 스케일은 각도를 보존하지만, 카메라 기준 몸통 전체의 평행 이동과 신뢰도 마스크로 가려진 관절은 손실됩니다. 깊이와 가려짐은 단안 관절 추정치입니다.</p>
<p>이 세 동작의 10개 검토 구간에서 HPM의 깊이 보정값 중앙값은 어깨 너비 단위로 {median_dz:+.3f}였습니다. 학습은 행동 분류 손실을 사용했고 별도의 관절 깊이 정답은 없었습니다. 이 변화는 입력 추정치 대비 변화량으로, 물리적 정확도 개선 여부는 알 수 없습니다. J는 보정 게이트와 관절 관계 경로를 함께 시험했으므로 두 변경의 기여는 개별 확인이 필요합니다.</p>
<h2>독립 영상 평가</h2>
<p>현재 녹화와 잘라낸 영상은 같은 원천입니다. 별도 작업 폴더의 휠체어 영상은 이전 HPM 데모에서 이미 검토한 영상입니다. 최종 독립 평가 결과를 보류했습니다. 새 녹화에는 05·07·11을 포함한 학습 예시와 별도의 검증 주석이 필요합니다.</p>
<p><a href="hpm_frozen.pt">고정 체크포인트</a>는 9개 학습 라벨만 평가합니다. 이 평가 탭을 재현하려면 상위 폴더의 <code>experiment.py</code>, <code>audit_geometry.py</code>, <code>frame_images.py</code>, <code>render_visuals.py</code>를 사용합니다. 독립 입력 형식은 <a href="../independent_input.txt">독립 입력 안내</a>에 있습니다.</p>
</html>""", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
