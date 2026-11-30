"""Render matching V1/V2/V3 frames, continuous weights and learned decisions."""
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

from model_v3 import JOINTS
from hpm_model import EDGES

ABBR=("LS","RS","LE","RE","LW","RW","LH","RH")


def lattice(ax, data, i, j, scale, title):
    prefix=f"scale{scale}_"
    center=data[prefix+"centers"]
    weight=data[prefix+"xy_weights"][0,i,j]
    pose=data["input_xyz"][0,i,j]
    spacing=np.linalg.norm(center[1]-center[0])
    tiles=[RegularPolygon(tuple(p),6,radius=spacing/np.sqrt(3)) for p in center]
    coll=PatchCollection(tiles,cmap="Blues",edgecolor="#9eafbd",linewidth=.6)
    coll.set_array(weight)
    coll.set_clim(0,1)
    ax.add_collection(coll)
    nearest=int(data[prefix+"cell"][0,i,j])
    ax.scatter(*pose[:2],color="#c64e41",s=30,zorder=4)
    ax.plot([pose[0],center[nearest,0]],[pose[1],center[nearest,1]],"--",color="#8b3731")
    for idx in np.argsort(weight)[-4:]:
        if weight[idx]>=.02:
            ax.text(*center[idx],f"{weight[idx]:.2f}",ha="center",va="center",
                    fontsize=7,color="white" if weight[idx]>.46 else "#163c50")
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set(xlabel="X",ylabel="Y")
    ax.tick_params(labelsize=8)


def poses(ax, points, valid, colour, label):
    xy=points[:,[0,2,1]]
    for a,b in EDGES:
        if valid[a] and valid[b]:
            ax.plot(*xy[[a,b]].T,color=colour,lw=1.2)
    ax.scatter(*xy[valid].T,color=colour,s=11,label=label)


def render_frame(project,out,item,predictions):
    name,i=item["segment_id"],item["time_index"]
    v4=project/"research_foundation/hpm_v4/run"
    v2=project/"research_foundation/hpm_v2/run"
    files=[v2/f"I_hpm_gru_{name}.npz",v2/f"ordered_concat_{name}.npz",
           out/f"v3_hard_offset_{name}.npz",out/f"v3_integrated_frozen_{name}.npz"]
    with_files=[np.load(p,allow_pickle=False) for p in files]
    old,prior,hard,new=with_files
    assert all(int(d["frame_ids"][i])==item["frame"] for d in with_files)
    conf=new["confidence"][0,i]
    j=max((4,5),key=lambda k:conf[k])
    assert conf[j]>0
    fig=plt.figure(figsize=(17,12),layout="constrained")
    fig.suptitle(f"{name}  |  clip frame {item['frame']}  |  {ABBR[j]} weights  |  V1, V2, V3",
                 fontsize=16,fontweight="bold")
    for pos,kind,title in [(1,"source","Source frame"),(2,"overlay","2D observation")]:
        ax=fig.add_subplot(3,4,pos)
        ax.imshow(plt.imread(v4/f"{name}_{kind}.jpg"))
        ax.axis("off")
        ax.set_title(title)
    lattice(fig.add_subplot(3,4,3),hard,i,j,0,"Hard assignment · pitch 1.05")
    lattice(fig.add_subplot(3,4,4),new,i,j,0,"Continuous interpolation · pitch 1.05")
    lattice(fig.add_subplot(3,4,5),new,i,j,1,"Fine interpolation · pitch 0.70")
    ax=fig.add_subplot(3,4,6)
    weight=new["scale0_z_weights"][0,i,j]
    ax.bar(np.arange(-2,3),weight,color="#467b94")
    ax.set(title="Adjacent Z slice weights",xlabel="Normalized depth center",ylim=(0,1))
    ax.set_xticks(range(-2,3))
    ax=fig.add_subplot(3,4,7,projection="3d")
    valid=conf>0
    for x,color,label in [(new["input_xyz"],"#2d4e63","MediaPipe"),
                           (old["refined_xyz"],"#c1783d","V1"),
                           (prior["refined"],"#82619a","V2"),
                           (new["refined"],"#3a875c","V3")]:
        poses(ax,x[0,i],valid,color,label)
    ax.set_title("Estimated 3D skeletons")
    ax.set(xlim=(-2,2),ylim=(-2,2),zlim=(-2,1.5),xlabel="X",ylabel="Depth")
    ax.set_xticks([-2,0,2]); ax.set_yticks([-2,0,2]); ax.set_zticks([-2,0,1])
    ax.tick_params(labelsize=8,pad=1)
    ax.legend(fontsize=7,loc="upper left")
    ax=fig.add_subplot(3,4,8)
    rank=new["order"][0,i,j]
    hypothesis=new["bank_xyz"][0,i,j,:,2][rank]
    base=(new["bank_xyz"][0,i,j,:,2]*new["bank_probability"][0,i,j]).sum()
    chosen=new["refined"][0,i,j,2]
    score=new["bank_selected_weights"][0,i,j,rank]
    ax.scatter(hypothesis, np.arange(1,8), c=score, cmap="magma",vmin=0,vmax=1,s=28+90*score)
    ax.axvline(base,color="#91614a",ls="--",label="V2-weighted bank")
    ax.axvline(chosen,color="#348263",ls="-.",label="V3 same-sign top-k")
    ax.set(title="Same candidates · rank and depth",xlabel="Depth / shoulder width",ylabel="Learned rank")
    ax.set_yticks(range(1,8));ax.invert_yaxis();ax.legend(fontsize=7)
    for n,key in enumerate(("spatial","anatomical","temporal"),9):
        ax=fig.add_subplot(3,4,n)
        w=new[f"edge_weight_{key}"][0,i]
        ax.imshow(w,cmap="Blues",vmin=0,vmax=1,aspect="auto")
        ax.set_title(f"Molecular · {key}")
        ax.set_yticks(range(8),ABBR,fontsize=7)
        ax.set_xticks(range(2 if key=="temporal" else 8),
                      ["t-1","t+1"] if key=="temporal" else ABBR,fontsize=7)
    ax=fig.add_subplot(3,4,12)
    ax.axis("off")
    methods=[("True label",item["actual"]),("V1 HPM",predictions["v1_hpm_gru"]),
             ("V2 ordered",predictions["v2_ordered_concat"]),
             ("V3 main / before",predictions["C_relationship_mlp"]),
             ("V3 integrated / after",predictions["v3_integrated_frozen"])]
    for k,(a,b) in enumerate(methods):
        y=.96-k*.19
        ax.text(.06,y,a,transform=ax.transAxes,fontsize=10,color="#476173")
        ax.text(.06,y-.08,b,transform=ax.transAxes,fontsize=12,weight="bold")
    result=f"{name}_continuous_v3.png"
    fig.savefig(out/result,dpi=128)
    plt.close(fig)
    viewer=dict(segment=name,frame=item["frame"],actual=item["actual"],valid=valid.tolist(),
                main=predictions["C_relationship_mlp"],final=predictions["v3_integrated_frozen"],
                skeletons=[a[0,i].tolist() for a in
                           (new["input_xyz"],old["refined_xyz"],prior["refined"],new["refined"])],
                candidates=new["bank_xyz"][0,i].tolist(),weights=new["bank_probability"][0,i].tolist(),
                selected=new["bank_selected_weights"][0,i].tolist(),order=new["order"][0,i].tolist(),
                average=(new["bank_xyz"][0,i,:,:,2]*new["bank_probability"][0,i]).sum(-1).tolist(),
                xy_coarse=new["scale0_xy_weights"][0,i].tolist(),xy_fine=new["scale1_xy_weights"][0,i].tolist())
    for wrapper in with_files:
        wrapper.close()
    return result,viewer


def run(project,out):
    source=project/"research_foundation/hpm_v4/run/visual_selection.json"
    items=json.loads(source.read_text(encoding="utf-8"))
    report=json.loads((out/"real_results.json").read_text(encoding="utf-8"))
    dep=json.loads((out/"depth_results.json").read_text(encoding="utf-8"))
    audit=json.loads((out/"hex_audit.json").read_text(encoding="utf-8"))
    from experiment import read
    pred=read(out/"predictions.csv")
    pictures,viewer=[],[]
    for item in items:
        variants={r["model"]:r["prediction"] for r in pred if r["segment_id"]==item["segment_id"]}
        picture,details=render_frame(project,out,item,variants)
        pictures.append((item,picture))
        viewer.append(details)
    template=Path(__file__).with_name("viewer_template.html").read_text(encoding="utf-8")
    (out/"viewer.html").write_text(template.replace("__RESULT_DATA__",json.dumps(viewer,ensure_ascii=False)),
                                  encoding="utf-8")
    names=["C_relationship_mlp","v1_hpm_gru","v2_ordered_concat","v3_integrated_frozen"]
    fig,axes=plt.subplots(1,4,figsize=(16,4.8),layout="constrained")
    for ax,key in zip(axes,names):
        cm=np.asarray(report["runs"][key]["confusion_true_rows"])
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=10)
        for (i,j),v in np.ndenumerate(cm):
            if v:
                ax.text(j,i,str(v),ha="center",va="center",fontsize=8,color="white" if v>=6 else "#254455")
        ax.set_xticks(range(12),[f"{x:02d}" for x in range(12)],fontsize=7)
        ax.set_yticks(range(12),[f"{x:02d} ({k})" for x,k in enumerate(cm.sum(1))],fontsize=7)
        ax.set(title=key.replace("_"," "),xlabel="Predicted",ylabel="Truth (support)")
    fig.savefig(out/"confusion_v3.png",dpi=140);plt.close(fig)
    rows="".join(f"<tr><th>{escape(k)}</th><td>{v['correct']}/{v['total']} · {v['accuracy']:.1%}</td>"
                 f"<td>{v['macro_f1']:.3f}</td><td>{v['trainable']:,}</td>"
                 f"<td>{v['fixed']}</td><td>{v['broken']}</td></tr>" for k,v in report["runs"].items())
    depth="".join(f"<tr><th>{escape(k)}</th><td>{v['standard']['mae_cm']:.2f}</td><td>{v['stress']['mae_cm']:.2f}</td>"
                  f"<td>{v['stress']['oracle_all_cm']:.2f}</td><td>{v['stress']['best_candidate_mean_rank']:.2f}</td>"
                  f"<td>{v['stress']['sign_accuracy']:.1%}</td><td>{v['stress']['mixed_sign_gap_count']}</td></tr>"
                  for k,v in dep["methods"].items())
    cells=[]
    for key in ("v3_hard_offset","v3_soft_write","v3_continuous","v3_fine","v3_multires"):
        for index in range(len(audit[key][0]["scales"])):
            a=[r["scales"][index] for r in audit[key]]
            n=sum(r["valid"] for r in a)
            shared=sum(r["nearest_cell_collisions"] for r in a)
            err=sum(r["nearest_xy_error_sum"] for r in a)/n
            eff=sum(r["effective_xy_cells_sum"] for r in a)/n
            jump=np.mean([r["boundary_jump"] for r in audit[key]])
            cells.append(f"<tr><th>{key}</th><td>{a[0]['pitch']:.2f}</td><td>{a[0]['cells']}</td>"
                         f"<td>{shared/n:.1%}</td><td>{err:.3f}</td><td>{eff:.2f}</td><td>{jump:.4f}</td></tr>")
    images="".join(f'<figure><a href="{name}"><img src="{name}" alt="{i["actual"]}"></a>'
                   f'<figcaption>{i["actual"]} · 프레임 {i["frame"]}</figcaption></figure>'
                   for i,name in pictures)
    (out/"START_HERE.html").write_text(f"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ACCESS DANCE HPM-Net V3</title>
<style>body{{font:16px/1.65 "Malgun Gothic",sans-serif;color:#163143;max-width:1200px;margin:32px auto;padding:0 18px}}
table{{border-collapse:collapse}}th,td{{text-align:left;padding:5px 10px;border-bottom:1px solid #cbd7df}}
img{{max-width:100%;height:auto}}figure{{margin:24px 0}}a{{color:#15669b}}</style>
<h1>ACCESS DANCE HPM-Net V3</h1>
<p>같은 49구간·11개 안무 시간대에서 한 묶음씩 검증했습니다. 원본과 좌우 반전본의 사용을 번갈아 적용했습니다. 12개 연구 ID 중 05·07·11은 학습 표본이 없어 이번 정확도에 포함되지 않습니다.</p>
<p>관계 MLP 보완 실험은 각 검증 묶음에서 기존 관계 MLP의 예측이 재현되는지 확인했습니다. α는 0.25로 고정하고 보완층을 0으로 초기화했습니다. Joint는 원본 경로도 작은 학습률로 업데이트하므로 동일한 추가 학습률을 쓰는 관계 MLP 단독 대조군을 붙였습니다.</p>
<table><thead><tr><th>모델</th><th>정확도</th><th>Macro F1</th><th>학습 가능 파라미터</th><th>관계 MLP 오답 수정</th><th>관계 MLP 정답 훼손</th></tr></thead><tbody>{rows}</tbody></table>
<p><a href="predictions.csv">구간별 비교</a> · <a href="paired_changes.csv">보완한 오답과 훼손한 정답</a> · <a href="class_metrics.csv">12개 ID별 Precision·Recall·F1·표본 수</a> · <a href="real_results.json">혼동행렬·학습 로그</a></p>
<img src="confusion_v3.png" alt="네 비교 모델의 혼동행렬">
<h2>Continuous Hex</h2>
<p>V2는 이미 XYZ·상대 XYZ·관절 ID를 보존했습니다. V3는 동일 정육각 격자와 7탭을 유지하며 XY 가우스 가중치와 인접 Z 층의 선형 가중치로 쓰고 읽습니다. 다중 해상도는 커널을 공유해 두 해상도의 출력을 평균합니다. 셀 공유는 보간 모델에서도 최근접 셀 기준으로 계산했으며 양자화 단위는 어깨 너비입니다. 경계 변화는 한 관절을 경계 양쪽 0.001씩 옮긴 통제 입력에서 실제 학습된 표현의 L2 차이입니다.</p>
<p>XY 가중치는 <code>wᵢⱼ = softmaxⱼ(−‖Pᵢ−Cⱼ‖² / (2(0.55·pitch)²))</code>입니다. Z는 두 인접 층 중심의 거리로 선형 보간하며 격자 범위 밖에서는 가장자리 층을 사용합니다. 셀·층을 함께 읽는 가중치는 두 가중치의 곱입니다. 연속 좌표와 관절 ID는 별도로 입력하고, 상대 좌표는 사용한 중심과의 차이로 보존합니다.</p>
<table><thead><tr><th>모델</th><th>Pitch</th><th>셀/층</th><th>최근접 셀·층 공유</th><th>최근접 XY 오차</th><th>유효 XY 셀 수</th><th>경계 변화 L2</th></tr></thead><tbody>{''.join(cells)}</tbody></table>
<p><a href="hex_audit.json">폴드별 공간 기록과 원본 좌표 재구성 검사</a> · <a href="checks.json">경계·가중치·좌우 교환 검사</a></p>
<h2>Particle Ranking</h2>
<p>모든 방식은 고정된 V2 다중 깊이 후보를 사용합니다. 학습과 다른 시드의 합성 시퀀스에서 평가했고, 단위는 어깨 너비를 31cm로 가정한 값입니다. 상위 세 후보를 유지한 비교는 최상위 후보와 같은 부호에서만 가중 추정합니다. 실제 영상에는 깊이 정답이 없습니다.</p>
<table><thead><tr><th>방법</th><th>정상 Z MAE cm</th><th>부호 교란 Z MAE cm</th><th>최선 후보 cm</th><th>최선 후보 평균 순위</th><th>부호 정확도</th><th>반대 부호 사이 추정</th></tr></thead><tbody>{depth}</tbody></table>
<p><a href="depth_results.json">후보 순위·시간 변화 오차·학습 로그</a></p>
<h2>같은 실제 프레임의 중간 출력</h2>
<p>후보, 보간 가중치, 3D 추정 및 관계 행렬은 학습에서 해당 시간대를 제외한 모델의 출력입니다. 진한 색의 관계는 실제 이웃 가중치입니다. 예측은 프레임을 포함한 구간 기준입니다.</p>
<p><a href="viewer.html">3D 회전 보기와 관절별 후보 순위</a></p>
{images}
<p>학습·개발·최종 테스트는 녹화와 출연자 단위로 분리합니다. <a href="../data_plan.html">외부 데이터 확보와 독립 평가 입력</a></p>
<p><a href="v3_continuous_frozen.pt">연속 Hex 보완 모델</a> · <a href="v3_paired_frozen.pt">전체 통합 모델</a> · <a href="release_checks.json">구간·텐서·분할 검사</a></p>
</html>""",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.project,a.output)
