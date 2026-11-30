"""Render V1 versus V2 using the same captured model frames and tensors."""
import argparse
import json
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import RegularPolygon
import numpy as np

from model_v2 import JOINTS
from hpm_model import EDGES

ABBR = ["LS","RS","LE","RE","LW","RW","LH","RH"]


def skeleton(ax, xyz, valid, color, label):
    xyz = xyz[:, [0,2,1]]
    for i, j in EDGES:
        if valid[i] and valid[j]:
            ax.plot(*xyz[[i,j]].T, color=color, lw=1.4)
    ax.scatter(*xyz[valid].T, color=color, s=13, label=label)


def cloud(ax, data, i, modern):
    xyz = data["candidates_xyz" if modern else "particle_xyz"][0,i]
    mask = data["candidates_valid" if modern else "particle_mask"][0,i]
    prob = data["candidates_probability" if modern else "particle_weight"][0,i]
    pts = xyz[mask][:,[0,2,1]]
    ax.scatter(*pts.T,c=prob[mask],cmap="magma",vmin=0,vmax=1,s=10+65*prob[mask])
    skeleton(ax, data["input_xyz"][0,i], data["confidence"][0,i] > 0, "#428384", "input")
    ax.set_title(("V2" if modern else "V1")+" particles\nColor and size encode weight")


def hex_map(ax, data, i):
    centers = data["cell_centers"]
    x = np.linalg.norm(data["hex_feature"][0,i],axis=-1)
    occupied = data["hex_occupied"][0,i]
    radius = np.linalg.norm(centers[1]-centers[0]) / np.sqrt(3)
    z = data["depth_centers"]
    for a, d in enumerate(z):
        points = centers.copy()
        points[:,0] *= .21
        points[:,1] *= .27
        points[:,0] += 2.3 * a
        patches = [RegularPolygon((float(u),float(v)), 6, radius=.23*radius) for u,v in points]
        coll = PatchCollection(patches,cmap="viridis",edgecolor="#bbc8d0",linewidth=.25)
        coll.set_array(np.ma.masked_where(~occupied[a],x[a]))
        coll.set_clim(0,max(1e-6,float(x.max())))
        ax.add_collection(coll)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(z))*2.3, [f"{a:+.0f}" for a in z])
    ax.set_yticks([])
    ax.set_xlabel("Z slice · common activation scale")
    ax.set_title("V2 hex activation · L2 norm")


def adjacency(ax, value, title, is_time=False):
    im = ax.imshow(value, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(8),ABBR,fontsize=7)
    ax.set_xticks(range(2 if is_time else 8),["t-1","t+1"] if is_time else ABBR,fontsize=7)
    ax.set_title(title)
    return im


def panels(legacy, out, report, selection):
    key = selection["segment_id"]
    old = np.load(out / f"I_hpm_gru_{key}.npz", allow_pickle=False)
    new = np.load(out / f"temporal_{key}.npz", allow_pickle=False)
    i = selection["time_index"]
    assert int(old["frame_ids"][i]) == int(new["frame_ids"][i]) == selection["frame"]
    entries = {(a["run"],a["segment"]):a for a in report["trace_index"]}
    before, after = entries["I_hpm_gru",key], entries["temporal",key]
    ordered = entries[report["visual_followup_model"], key]
    fig = plt.figure(figsize=(17,12),layout="constrained")
    fig.suptitle(f"{key} · frame {selection['frame']} · held-out {after['group']}", fontsize=17, weight="bold")
    for n, file, title in [(1,"source","Source frame"), (2,"overlay","MediaPipe 2D · same frame")]:
        ax = fig.add_subplot(3,4,n)
        ax.imshow(plt.imread(legacy / f"{key}_{file}.jpg"))
        ax.set_title(title)
        ax.axis("off")
    pos = new["input_xyz"][0,i]
    valid = new["confidence"][0,i] > 0
    ax = fig.add_subplot(3,4,3,projection="3d")
    skeleton(ax,pos,valid,"#265780","MediaPipe XYZ")
    skeleton(ax,old["refined_xyz"][0,i],valid,"#e29b49","V1")
    skeleton(ax,new["refined"][0,i],valid,"#43865e","V2")
    ax.set_title("3D input and inferred coordinates")
    ax.legend(fontsize=7,loc="upper left")
    hex_map(fig.add_subplot(3,4,4),new,i)
    cloud(fig.add_subplot(3,4,5,projection="3d"),old,i,False)
    cloud(fig.add_subplot(3,4,6,projection="3d"),new,i,True)
    for ax in fig.axes:
        if ax.name == "3d":
            ax.set(xlim=(-2,2),ylim=(-2,2),zlim=(-2,1.5),xlabel="X",ylabel="Z depth")
            ax.set_xticks([-2,0,2]); ax.set_yticks([-2,0,2]); ax.set_zticks([-2,0,1])
            ax.tick_params(labelsize=8,pad=1)
            ax.view_init(elev=16,azim=-62)
    adjacency(fig.add_subplot(3,4,7),new["edge_weight_spatial"][0,i],"Spatial attention")
    adjacency(fig.add_subplot(3,4,8),new["edge_weight_anatomical"][0,i],"Anatomical attention")
    adjacency(fig.add_subplot(3,4,9),new["edge_weight_temporal"][0,i],"Temporal attention",True)
    ax = fig.add_subplot(3,4,10)
    branch = new["branches"][0,i]
    im = ax.imshow(branch,cmap="coolwarm",aspect="auto", vmin=-3,vmax=3)
    ax.set_yticks(range(3),["A original","B spatial","C relationship"])
    ax.set_xlabel("Learned feature channel")
    ax.set_title("Branch features")
    fig.colorbar(im,ax=ax,shrink=.6)
    ax = fig.add_subplot(3,4,11)
    weight = new["fusion_weight"][0,i]
    ax.bar(["A","B","C"],weight,color=["#36779e","#d58950","#527e58"])
    ax.set_ylim(0,1)
    ax.set_title("Actual input-dependent fusion")
    for x,v in enumerate(weight):
        ax.text(x,v+.025,f"{v:.2f}",ha="center")
    ax = fig.add_subplot(3,4,12)
    ax.axis("off")
    text = (f"True label\n{after['actual']}\n\nV1 segment prediction\n{before['predicted']}"
            f"\n\nV2 adaptive + GRU\n{after['predicted']}\n\nV2 ordered concat\n{ordered['predicted']}")
    ax.text(.05,.94,text,transform=ax.transAxes,va="top",fontsize=12,linespacing=1.20)
    name = f"{key}_v1_v2.png"
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def confusion(out, runs, names):
    fig, axes = plt.subplots(1,3,figsize=(15,4.7),layout="constrained")
    for ax, name in zip(axes,names):
        matrix = np.asarray(runs[name]["confusion_true_rows"])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=10)
        for (i,j), v in np.ndenumerate(matrix):
            if v:
                ax.text(j,i,str(v),ha="center",va="center",color="white" if v>=6 else "#163449")
        ax.set_title(name.replace("_"," "))
        ax.set_xticks(range(12),[f"{i:02d}" for i in range(12)])
        ax.set_yticks(range(12),[f"{i:02d} ({n})" for i,n in enumerate(matrix.sum(1))])
        ax.set(xlabel="Predicted study ID",ylabel="True study ID (support)")
    fig.savefig(out / "confusion_v2.png", dpi=140)
    plt.close(fig)


def run(project, out):
    legacy = project / "research_foundation/hpm_v4/run"
    report = json.loads((out / "real_results.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "v1_information_audit.json").read_text(encoding="utf-8"))
    depth = json.loads((out / "depth_results.json").read_text(encoding="utf-8"))
    checks = json.loads((out / "implementation_checks.json").read_text(encoding="utf-8"))
    selections = json.loads((legacy / "visual_selection.json").read_text(encoding="utf-8"))
    figures = [(a,panels(legacy,out,report,a)) for a in selections]
    runs = report["runs"]
    v2 = ["concat","residual","fixed","gated","adaptive","temporal","ordered_concat","ordered_concat_no_edges"]
    strongest = max(v2, key=lambda key: runs[key]["macro_f1"])
    confusion(out,runs,["C_relationship_mlp","I_hpm_gru",strongest])
    rows = "".join(
        f"<tr><th>{escape(name)}</th><td>{r['correct']}/{r['total']} · {r['accuracy']:.1%}</td>"
        f"<td>{r['macro_f1']:.3f}</td><td>{r['trainable']:,}</td></tr>"
        for name,r in runs.items())
    figures_html = "".join(f'<figure><a href="{name}"><img src="{name}" alt="{a["actual"]}"></a>'
                           f'<figcaption>{a["actual"]} · 원본 프레임 {a["frame"]}</figcaption></figure>'
                           for a,name in figures)
    folds = audit["folds"]
    collided = sum(f["collided_joints"] for f in folds)
    valid_joints = sum(f["valid_joint_count"] for f in folds)
    before = np.mean([f["cosine_before_molecular_same_weights"] for f in folds])
    after = np.mean([f["cosine_after_molecular_same_weights"] for f in folds])
    old_stress = depth["legacy_replay"]["stress"]
    wide = depth["strategies"]["multiple"]["stress"]
    v1_tiny = checks["tiny"]["results"]["I_hpm_gru"]
    v2_tiny = checks["tiny"]["results"]["temporal"]
    probe_rows = "".join(f"<tr><th>{escape(key)}</th><td>{r['correct']}/{r['total']}</td>"
                         f"<td>{r['macro_f1']:.3f}</td></tr>" for key,r in audit["stages"].items())
    (out / "START_HERE.html").write_text(f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ACCESS DANCE HPM-Net V2</title>
<style>body{{font:16px/1.65 "Malgun Gothic",sans-serif;color:#183246;max-width:1150px;margin:32px auto;padding:0 18px}}
table{{border-collapse:collapse}}td,th{{padding:4px 10px;border-bottom:1px solid #cbd7df;text-align:left}}
a{{color:#15689c}}img{{max-width:100%;height:auto}}figure{{margin:26px 0}}</style>
<h1>ACCESS DANCE HPM-Net V2</h1>
<p>9개 동작의 49구간에서 안무 시간대 11개를 한 묶음씩 검증했습니다. 결과표는 동일한 좌우 반전, 시드 42, AdamW 학습률 0.004, 14회 학습 조건입니다. 12개 연구 ID 중 05 Arm Circle, 07 Torso Twist, 11 Transition의 검증 표본은 0입니다.</p>
<p>이전 57.1%는 같은 49구간에서 관절 관계의 시간 요약을 사용한 릿지 분류기의 결과입니다. 그 실험은 학습 구간의 원본과 좌우 반전본을 함께 넣었으며 HPM 연산을 사용하지 않았습니다. 아래 MLP·HPM 비교는 학습 업데이트 수가 같도록 원본과 반전본을 번갈아 사용했습니다.</p>
<table><thead><tr><th>모델</th><th>정확도</th><th>Macro F1</th><th>학습 파라미터</th></tr></thead>
<tbody>{rows}</tbody></table>
<p><a href="real_results.json">혼동행렬·폴드별 손실·Gradient Norm</a> · <a href="real_class_metrics.csv">클래스별 Precision·Recall·F1·표본 수</a> · <a href="real_predictions.csv">구간별 예측</a></p>
<img src="confusion_v2.png" alt="관계 MLP, V1 HPM, V2 모델의 혼동행렬">
<h2>모듈 진단과 합성 깊이</h2>
<p>V1에서 유효 관절 {valid_joints:,}개 중 {collided:,}개가 다른 관절과 같은 XY 셀·Z 층을 공유했습니다. 그 위치에서 읽은 Hex 특징은 같았습니다. 셀의 원본 XYZ 평균과 분류기의 관절 슬롯은 유지되지만, 같은 셀의 개별 관절을 그 셀 특징만으로 복원할 수는 없습니다. 5×25칸에 있는 공간 특징의 전역 평균은 시점당 8값입니다.</p>
<table><thead><tr><th>고정 V1 특징</th><th>동일 릿지 분류기 정답</th><th>Macro F1</th></tr></thead><tbody>{probe_rows}</tbody></table>
<p>관절 간 특징의 평균 코사인 유사도는 Molecular 전달 전 {before:.3f}, 전달 후 {after:.3f}였습니다. 이웃 전달 후 더 비슷해졌으나, 동일한 읽기 방식의 구분 점수는 떨어지지 않았습니다. 전체 모델의 성능 저하를 관계 평균화 하나로 설명할 수 없습니다. 입자 가중치 0.75 초과 사례는 이 검증에서 0개였습니다.</p>
<p>합성 부호 교란에서 기존 체크포인트의 활성 후보 중 최적 오차가 {old_stress['active_candidate_oracle_mae_cm']:.2f}cm인 조건에서 실제 혼합 깊이 오차는 {old_stress['mixture_mae_cm']:.2f}cm였습니다. 다중 깊이 후보는 최적 오차를 {wide['active_candidate_oracle_mae_cm']:.2f}cm로 낮췄지만 실제 혼합 깊이 오차는 {wide['mixture_mae_cm']:.2f}cm였습니다. 최적값은 정답을 미리 아는 경우의 진단용 수치입니다.</p>
<p>Tiny Dataset 검사에서 V1과 V2는 각각 6/6으로 학습 예시를 맞혔습니다. 최종 학습 손실은 각각 {v1_tiny['final_training_loss']:.6f}, {v2_tiny['final_training_loss']:.6f}였습니다. V1의 불연속 후보 마스크는 미분되지 않습니다. V2의 연속 가중치에는 합성 검사에서 모든 후보 점수에 기울기가 전달됐습니다.</p>
<p><a href="implementation_checks.json">Tiny Dataset Overfit 및 마스크 검사</a> ·
<a href="v1_information_audit.json">실제 V1 중간 특징과 고정 분류기 결과</a> ·
<a href="depth_results.json">후보 커버리지, 순위, 선택 오차, 깊이 부호 및 합성 행동 점수</a> ·
<a href="failure_frame_features.csv">오분류 동작의 프레임별 팔 길이·깊이·각도·교차</a></p>
<p>합성 깊이는 어깨 너비 31cm로 환산했습니다. 실제 영상에서는 MediaPipe 및 HPM의 추정 좌표만 비교하므로 깊이 복원 정확도를 계산하지 않습니다.</p>
<p>Forward Reach는 영상 평면의 팔 길이 변화와 원본 관절 Z가 다른 신호를 보였습니다. 잡힌 손과 팔꿈치가 안정적인 구간에 대해 RGB 손·팔 패치의 변화를 별도 입력으로 비교할 수 있습니다. 이번 실험은 관절 입력으로 고정했습니다. Arm Cross의 V3_43은 양팔 전체 선분이 2D에서 4프레임, 3D의 XY 투영에서 5프레임 교차했습니다. Side Lean의 V3_46은 몸통 기울기가 약 32° 변하는 동안 팔의 좌우 거리도 움직였습니다. 동작 동시 발생은 기존 1개 라벨의 혼동과 함께 검토해야 합니다.</p>
<h2>실제 프레임과 순전파 출력</h2>
<p>2D 관절은 v3 영상 평면 추정입니다. Hex, Particle, 관계 가중치, 경로 활성값 및 결합 가중치는 해당 구간을 학습에서 제외한 V1과 V2 Adaptive + GRU의 실제 텐서입니다. V2 순서 보존 결합의 예측도 함께 표시했습니다. 그 모델의 결합은 연결 연산이므로 별도 가중치가 없습니다. 관계 행렬은 수신 관절이 행, 발신 관절이나 이웃 시간이 열입니다. 예측은 전체 구간 기준입니다.</p>
{figures_html}
<p>독립 영상 점수는 아직 없습니다. 한 녹화의 시간대 검증으로는 새 출연자와 새 영상 성능을 판단할 수 없습니다. <a href="frozen_v2.pt">고정 체크포인트</a> · <a href="../independent_input.txt">독립 평가 준비</a></p>
</html>""",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.project,args.output)
