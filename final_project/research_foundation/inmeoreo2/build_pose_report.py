from pathlib import Path
import json,csv,base64,statistics,html
from collections import Counter

root=Path('HPM-Pose-Study')
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def table(head,rows):
    def cell(t): return html.escape(str(t))
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+cell(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def img(path,caption):
    return '<figure><img alt="'+html.escape(caption)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"><figcaption>'+caption+'</figcaption></figure>'
def link(label,url):return '<a href="'+url+'">'+label+'</a>'
def avg(rows,key):return statistics.mean(float(r[key]) for r in rows)
def display(rows,key):return f'{avg(rows,key):.2f}'
names=dict(mediapipe_archive='MediaPipe 기존',mediapipe_same_crop='MediaPipe 동일 크롭',rtmpose='RTMPose-m',mean_pose='학습 크롭 평균 자세',square='Square-Pose V0',roundtrip='육각 재표본화 + Square',hex='Hex-Pose V1',transfer='전이학습 Pose')
seeds=(416,417,418)
source={s:read(root/('evaluated' if s==416 else f'evaluated_{s}')/'metrics.csv') for s in seeds}
def lookup(s,name,j):return next(r for r in source[s] if r['model']==name and r['joint']==j)
def observations(s):return s if len(set(s))>1 else s[:1]
results=[]
for n in names:
    active=seeds if n in ('square','hex','roundtrip','transfer') else seeds[:1]
    rr=[lookup(s,n,'all') for s in active]
    results.append([names[n],'/'.join(f"{float(r['mean_px']):.2f}" for r in rr),display(rr,'mean_px'),f"{avg(rr,'normalized'):.3f}",
        ' · '.join(f"{r['hits']}/20" for r in rr), ' · '.join(lookup(s,n,'elbow')['hits']+'/5' for s in active),' · '.join(lookup(s,n,'wrist')['hits']+'/3' for s in active)])
models=['square','hex','roundtrip','transfer']
eff=[]
for n in models:
    runs=[json.loads((root/('runs' if s==416 else f'runs_{s}')/n/'run.json').read_text()) for s in seeds]
    r=runs[0]
    eff.append([names[n],f"{r['parameters']:,}",f"{r['checkpoint_bytes']/1024**2:.2f}",f"{r['training_loss_first_last'][0]:.3f} → {r['training_loss_first_last'][1]:.3f}",
        f"{r['first_gradient_l2']:.3f}",f"{r['wall_seconds']:.2f}",f"{r['batch1_forward_median_ms']:.2f}"])
action=read(root/'action/fusion_metrics.csv')
def act(n,p):
    rr=[r for r in action if r['model']==n and r['path']==p]
    return f"{100*avg(rr,'accuracy'):.1f}% / {avg(rr,'macro_f1'):.3f}"
action_rows=[[names[n],*[act(n,p) for p in ('P1','P3','P1+P3','P1+P2+P3')]] for n in ('mediapipe_archive','rtmpose','square','hex','transfer')]
candidates=read(root/'diagnostics/candidates.csv')
refine=read(root/'diagnostics/subpixel.csv')
diagnosis=[]
for n in models:
    rr=[r for r in candidates if r['model']==n]
    refined=[r for r in refine if r['model']==n]
    diagnosis.append([names[n],display(refined,'original_px'),display(refined,'refined_px'),
        ' · '.join(str(sum(int(r['top1_hit']) for r in rr if int(r['seed'])==s)) for s in seeds),
        ' · '.join(str(sum(int(r['oracle3_hit']) for r in rr if int(r['seed'])==s)) for s in seeds)])
records=json.loads((root/'data/manifest.json').read_text())['records']
train=[r for r in records if r['split']=='train']
pilot=[r for r in records if r['split']=='pilot']
boxes=read(root/'track_a_replay/target_boxes.csv')
syn=read(root/'diagnostics/synthetic_test.csv')
html_out='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ACCESS DANCE · HPM-Pose 실험 보고서</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#162b31;font:16px/1.72 "Malgun Gothic","Apple SD Gothic Neo",sans-serif;word-break:keep-all}main{max-width:1060px;margin:auto;background:white;padding:48px clamp(18px,5vw,66px) 64px}header{border-bottom:3px solid #21796d;padding:16px 0 24px}h1{font-size:clamp(30px,4vw,49px);line-height:1.22;margin:8px 0 14px;letter-spacing:-.055em}h2{font-size:25px;letter-spacing:-.045em;margin:44px 0 12px;color:#135b54}h3{font-size:19px;margin:24px 0 6px}p{margin:8px 0 14px}.date,figcaption{color:#506168;font-size:13px}strong{color:#124d47}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.52;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:9px 10px;border-bottom:1px solid #d8e3e0}th{background:#e7f2ee;color:#144f48}tr:nth-child(even){background:#f8faf9}.scroll{overflow-x:auto;margin:12px 0 20px}img{display:block;max-width:100%;height:auto;margin:auto}figure{margin:20px 0}figcaption{padding:7px 0}a{color:#145e77}code{word-break:break-all;font-size:.92em}.note{border-left:4px solid #20816f;padding:12px 18px;background:#eef6f2}li{margin-bottom:5px}@media print{body,main{background:white;max-width:none;padding:0}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}}</style><main>
<header><div class="date">ACCESS DANCE 연구 기록 · 2026년 12월 2일</div><h1>착석 댄스에서 RGB로 관절을 찾는 모델</h1><p>기존 자세 추정 재현, Square·Hex CNN 학습, 행동 분류 연결 실험</p></header>
<p class="note"><strong>RTMPose-m이 6프레임의 육안 기준점에 가장 가까웠다.</strong> 새 모델은 RGB 한 장에서 8개 관절을 독립적으로 출력했다. 세 초기화 평균에서 전이학습은 22.32px, Square는 25.94px, Hex는 27.94px였다. Hex의 이점은 이 실험에서 확인되지 않았다. 행동 분류에서 MediaPipe와 RTMPose는 세 경로 결합 시 정확도가 같은 61.5%였다.</p>
<h2>1. 어떤 자료를 비교했나</h2>
<p>지정한 원본의 <code>access_dance_final/hpm_pose</code>는 이미 Track A의 프레임 고정, 인물 선택, RTMPose·MediaPipe 비교를 담당한다. <code>report/hpm_pose_pilot</code>에는 실제 관절 CSV와 육안 주석이 있다. HPM-Net V1~V4는 행동 분류 연구이며 새 HPM-Pose는 개별 RGB 프레임의 관절 추정 연구다. 원본 RGB는 기존 프로젝트에서 가리키는 <code>AI_ML_UnityProject/AI_ML_Python_Final/final_project/data/raw_videos/seated_choreo.mp4</code>의 SHA-256을 대조했다. 624×540, 5,048프레임, 단일 녹화다.</p>'''
html_out+=table(['자료','수량·출처','이번 사용'],[
    ['기존 추정 결과','6개 구간 × 6프레임 = 36프레임','기존 MediaPipe 저장 좌표 복원, 동일 크롭 MediaPipe와 RTMPose-m 재추론'],
    ['실제 RGB + RTMPose 의사 라벨',f'{len(train)}프레임 · {len(set(r["segment"] for r in train))}구간 · 7개 시간대','모델 학습. 교사의 오차도 전달될 수 있음'],
    ['실제 영상 육안 기준점','6프레임 · 어깨 12, 팔꿈치 5, 손목 3, 골반 0','4개 시간대 전체를 자세 학습에서 제외. 동일 인물·녹화의 개발 파일럿'],
    ['실제 수동 교정 학습 / 독립 수동 평가','이번 실행에 사용한 자료 각 0프레임','독립 촬영·복수 평가자 검증 필요'],
    ['합성 기준 좌표','72프레임 학습 + 8프레임 평가','다른 인물 형상과 동작 계열을 보류한 별도 파이프라인 검증'],
    ['기존 행동 라벨','30개 정의, 이번 고정 구간 평가에는 9종 등장','기존 49구간·11개 시간대 ID와 원 연구 결과 보존']])
html_out+='''<p>고정 크롭 방식은 Mask R-CNN의 RGB 검출 중 화면 중앙 전경 인물을 고른 뒤 1.25배 여백을 두어 192×256으로 정렬한다. 실제 비교 프레임은 보관된 대상 상자를 사용했다. 자체 모델 입력은 동일 시야를 96×128로 축소하고 좌우 16픽셀씩 채웠다. 원본 MediaPipe는 기존 추적 입력을 사용하므로 크롭 효과를 보려면 두 번째 행과 비교한다.</p>
<h2>2. 같은 프레임에서의 2D 관절 오차</h2>
<p>오차는 원본 영상 픽셀의 유클리드 거리다. 정규화 오차는 각 프레임의 육안 기준 양어깨 거리로 나눈 뒤 평균했다. PCK 적중은 그 거리의 20% 이내다. 자체 모델의 시드 순서는 416, 417, 418이며 피험자·평가 프레임은 동일하다. 각 시드에 같은 20개 관절을 쓰므로 독립 표본 수는 20개로 유지된다.</p>'''
html_out+=table(['모델','시드별 오차 px','평균 px','정규화','전체 PCK','팔꿈치','손목'],results)
html_out+='''<p>Side Reach 2328번의 왼쪽 팔꿈치 각도는 기존 MediaPipe 86.1°, 동일 크롭 78.4°, RTMPose 167.9°였다. 영상에 보이는 편 팔의 형태는 RTMPose 결과에 가깝다. 왼쪽 손목의 정확한 기준점을 정하지 못해 이 팔의 각도 오차는 산출할 수 없다. 반대쪽 팔은 육안 40.3°, 기존 MediaPipe 40.1°, RTMPose 42.9°였다.</p>'''
html_out+=img(root/'evaluated/same_frame_comparison.png','같은 여섯 프레임, 시드 416. 노란 십자는 육안 기준점, 청록은 공연자의 왼팔, 주황은 오른팔이다. 128×128 입력을 확대했다.')
html_out+='''<h2>3. 모델이 실제로 무엇을 학습했나</h2><p><code>[B,3,128,128] RGB → 특징 추출 → [B,8,32,32] 관절별 로짓 → [B,8,2] XY</code>. Square는 3×3 합성곱을 쓰고 Hex는 행마다 반 칸 어긋난 정육각형 셀 중심에서 bilinear 표본을 얻는다. 셀 간 가로 간격은 127/32 입력 픽셀, 행 간격은 그 값의 √3/2다. 두 행의 인덱스를 달리해 중심과 여섯 이웃에 각기 학습 가능한 가중치를 적용한다. 두 행 패리티에서 여섯 등거리 이웃을 단위 임펄스로 검증했다.</p>
<p>Square 폭 24, Hex 폭 27이다. 각각 첫 특징층과 잔차 블록 4개, 4×4 풀링 기반 전체 크롭 문맥, 1×1 관절 헤드를 사용했다. 공간 합성곱의 bias는 없고 GroupNorm과 선형층 및 헤드에 학습 파라미터가 있다. 시드별 <code>run.json</code>에 모든 weight·bias 이름과 형상, <code>epoch_001.pt</code>와 <code>epoch_014.pt</code>에 실제 값을 보존했다. Hex의 재구성은 두 인접 행에서 각기 가로 보간한 값을 세로로 결합한다.</p>
<p>보간 대조군은 RGB를 육각 격자에 한 번 재표본화한 뒤 직교 좌표로 복원해 Square CNN을 적용했다. 원형과 같은 파라미터 수다. 세 모델의 학습 이미지·순서·최종 에포크·손실·최적화 조건을 맞췄다. Hex는 격자 표본 수, 채널 폭, 직교 좌표 복원 시점까지 달라져 단일 요인의 효과로 귀속하기 어렵다. 전이학습 모델은 COCO Mask R-CNN ResNet-50의 stem~layer2 가중치와 새 관절 헤드를 함께 학습했다. 용량이 큰 별도 비교군이다.</p>
<p>목표는 관절마다 σ=1.4 격자칸의 Gaussian 분포다. 공간 softmax 교차엔트로피에 주석 상태·크롭 내부 여부·신뢰도 가중치를 곱했다. AdamW, 학습률 0.001, weight decay 0.01, 배치 12, 14에포크. 마지막 체크포인트를 평가했다. 세 시드 모두 같은 모델 종류별로 별도 초기화했다.</p>'''
html_out+=table(['시드 416','파라미터','모델 MiB','학습 손실 1→14','첫 경사 L2','학습 초','CPU 추론 ms'],eff)
html_out+='''<p>추론 시간은 CPU 4개 스레드, 배치 1, 워밍업 5회 뒤 forward 40회의 중앙값이다. 검출·디코딩·좌표 후처리 비용은 제외했다. RTX 5070 Ti, 16,303 MiB, 드라이버 616.56을 확인했다. 전용 venv는 기존 mnist 환경의 CPU PyTorch를 읽는다. CUDA 텐서 생성은 “Torch not compiled with CUDA enabled”로 종료됐고 공식 CUDA wheel 호스트 접속도 거부됐다. GPU 학습 시간·메모리 수치는 미측정이다. CPU 프로세스 시간과 모델 파일 크기는 실행별 JSON에 있다.</p>'''
html_out+=img(root/'evaluated/heatmap_2328_square.png','Side Reach 2328번, Square의 8개 관절 확률 맵. 붉은색은 각 채널 최대값을 기준으로 한 상대 강도다. 개별 채널 간 신뢰도 비교에는 원시 NPZ를 사용한다.')
html_out+='''<h2>4. 실패 원인과 Particle 후보</h2><p>2328번에서 Square의 오른손목 오차는 시드 416 기준 103.14px였다. 평가 관절의 60%가 어깨여서 전체 평균이 손목 실패를 가린다. 독립 녹화·골반 수동 기준·우리 학습 데이터의 정밀한 가림 라벨이 없다. 자막과 다른 출연자의 팔이 겹치는 장면도 있다. 어떤 요인이 얼마만큼의 오차를 발생시켰는지는 추가 대조 실험이 필요하다.</p>
<p>평가점을 가장 가까운 32×32 격자 중심에 놓을 수 있다고 가정해도 평균 8.11px의 오차가 남는다. 동일 확률 맵에서 최대점 주변 3×3의 확률 중심을 읽는 사후 진단과, 관절마다 5×5 국소 최대 중 상위 세 후보를 뽑는 진단을 실행했다. Oracle은 정답에 가장 가까운 후보를 사후 선택한 상한이다.</p>'''
html_out+=table(['모델','argmax 평균 px','3×3 중심 평균 px','상위 1 적중 /20','최대 3후보 oracle /20'],diagnosis)
html_out+='''<p>현재 설정에서는 후보를 더 읽어도 기준 반경 안의 후보가 충분히 추가되지 않았다. Molecular 선택기를 학습하기 전에 손목의 올바른 후보를 생성하는 능력부터 확인할 근거다. 서브픽셀 이득은 같은 파일럿을 본 뒤 계산한 탐색 결과다. 다음 녹화에 디코더를 고정해 재검증한다.</p>
<h2>5. 기말 과제의 행동 분류까지 연결한 결과</h2><p>원본 49구간마다 기존 고정 시점 6개를 사용했다. 자세 모델을 학습한 7시간대·23구간에서 분류기를 학습하고 보류한 4시간대·26구간에서 평가했다. 이 실험은 별도 단일 분할이다. 과거의 11-fold 결과와 직접 차감해 개선량을 계산할 수 없다. 자체 자세는 고정 시드 416, 행동 분류기는 42·7·19의 세 초기화다.</p>
<p>Path 1은 골반 중심 상대 2D 좌표와 이동량, Path 2는 같은 RGB 검출 크롭의 ResNet-18 특징과 기존 HPM Visual 육각 공간 인코더, Path 3은 팔의 단위 방향·팔꿈치 코사인·어깨에서 손목까지의 거리다. 기존 GRU 분류기를 각 입력 폭에 맞춰 다시 학습했다. 조합 시 각 경로의 로그확률을 동일 가중치로 평균했다. 별도로 기존 MLP에 2D 특징을 넣은 결과도 저장했다. 3D 좌표를 채워 넣는 방식은 사용하지 않았다.</p>'''
html_out+=table(['2D 관절 입력','Path 1','Path 3','Path 1+3','Path 1+2+3'],action_rows)
html_out+=f'''<p>표 안의 값은 정확도 / 평가에 등장한 9개 클래스의 Macro F1이다. 공통 Path 2 단독은 {act('shared_rgb','P2')}였다. RTMPose는 RGB를 결합하면 정확도가 올랐지만 Square는 Path 1+3의 53.8%에서 세 경로 결합 시 50.0%로 내려갔다. 모든 조합에서 RGB를 추가할 이유는 관찰되지 않았다. Forward Reach와 Arm Cross가 평가에 각 2구간 있고 학습에는 각 0구간이다. 기존 분류기가 학습에 없는 클래스를 마스킹해 두 클래스의 recall은 모두 0이다. 새 안무를 각 클래스의 학습과 평가 양쪽에 확보해야 이 두 동작의 관절 입력별 성능을 분리할 수 있다. 전체 클래스별 precision·recall과 구간별 예측은 CSV에 담았다.</p>
<h2>6. 합성 데이터로 검증한 범위</h2><p>외부 에셋 없이 착석 마네킹의 몸통·팔·다리·의자와 바퀴를 절차적으로 구성했다. 정사영 카메라와 구 표면 깊이를 사용해 128×128 RGB, 카메라 기준 3D·재투영 2D, 미터 단위 표면 깊이, 신체 마스크, 관절 가림 플래그, 카메라와 동작을 함께 생성했다. 가림 판단은 투영 중심에서 최초로 만나는 표면의 소유 부위로 정한다. 관절 중심의 해부학적 가시성을 근사하는 규칙이다.</p>
<p>체형·팔 길이·의상색·시점·조도가 달라지는 4개 형상, 8동작 80프레임이다. 3개 형상과 6개 동작으로 72프레임을 학습하고, 새 형상의 Arm Cross·Arm Circle 8프레임을 보류했다. 합성 Square 8에포크 손실은 6.390→3.850, 보류한 가시 관절 {len(syn)}개에서 평균 오차는 {avg(syn,'error_px'):.2f}px다. 이 픽셀 단위는 합성 128×128 기준이다. 실제 영상 수치와 직접 비교할 수 없다.</p>'''
html_out+=img(root/'synthetic/rgb/072.png','보류한 합성 Arm Cross 예시. 관절 기준과 내보내기 포맷을 검증하기 위한 단순 형상이다.')
html_out+='''<p>실제 생성·학습에는 Python 참조 렌더러를 사용했다. 동일 기하를 읽는 Unity Editor 미리보기 코드도 작성하고 실행을 시도했다. Unity 2022.3.62f3가 라이선스 클라이언트 IPC를 열지 못해 반환 코드 199로 종료했다. Unity 렌더와 Blender 리그, 실제 참가자 체형을 반영하는 에셋은 검증 전이다.</p>
<h2>7. 다음 실험의 순서와 판정 기준</h2>'''
html_out+=table(['단계','실험 단위','판정 기준'],[
    ['독립 실제 주석','서로 다른 촬영·출연자·안무를 묶어 학습/개발/최종평가를 먼저 고정. 목표 150평가 프레임을 정면·측면·사선, 가림, 빠른 동작에 배분. 30장은 두 사람이 독립 주석','라벨러 간 px·어깨폭 오차와 불일치 기록. 8관절의 visible/occluded/out-of-frame/uncertain, 인물 ID, 양어깨 기준 기록. 각 손목·팔꿈치의 실제 분모 보고'],
    ['Track A','MediaPipe/RTMPose를 같은 크롭에서 재평가. RTMPose 착석 미세조정, 기존 관절 보정기는 각각 별도 모델로 기록','사람 주석만으로 사전 고정한 평가. 검출 실패와 다른 사람 선택도 별도 집계하고 미검출은 PCK 분모에 포함'],
    ['V0·V1 보강','입력 256, 히트맵 64, 고정된 서브픽셀 디코더를 한 조건씩 바꾸고 Square·Hex·보간 대조군을 같은 시드로 실행','크롭 및 입력 해상도 비용, 관절별 PCK·NME·실행 시간. 한 촬영 내 프레임 상관을 고려해 촬영 단위 차이 보고'],
    ['V2 Particle','국소 최대 XY·관절 ID·점수·이미지 특징, 유효한 경우 상대 깊이·이전 시점 연결을 저장','top-K oracle PCK와 실제 선택 PCK의 차이. Oracle이 낮으면 후보 생성 개선, 간극이 크면 선택기 학습'],
    ['V3 Molecular','어깨–팔꿈치–손목 연결과 프레임 간 연결을 분리해 점수 학습. 개인별 팔 길이 통계를 관측 신뢰도와 함께 사용','동일 후보에서 이미지 단독 대비 관계 추가의 오차. 한 가지 정상 각도나 체형을 강제하지 않음'],
    ['V4 Temporal','독립 프레임·이동 평균·적응 평활·이전 프레임 추적·시간 모델을 동일 원본 FPS에서 비교','온라인은 과거 입력만 사용. 오프라인 양방향을 별도 기록. 위치 오차와 손목 최고속도 감소·최대점 지연을 함께 평가'],
    ['V5 Depth / Track A 3D','RTMW3D·RTMPose+MotionBERT·MediaPipe 3D와 관절 정의, 축, 단위, 루트 정렬을 명시. metric 기준은 동기화된 교정 두 카메라 또는 합성 3D','절대/루트상대 MPJPE·Z MAE·팔꿈치 각도·전방/측면 부호와 신뢰도. 실제 단안 영상의 상대 깊이는 정답에서 제외'],
    ['V6 착석 특화·기말 데모','여러 실제 참가자·안무를 확보해 30개 라벨 중 학습 가능한 범위를 명시. 독립 동영상에서 예측 행동과 시각을 오버레이','녹화 단위 분할에서 Accuracy·Macro F1·클래스별 precision/recall 및 혼동표. 실제 사용 속도는 검출 포함 종단 지연으로 측정']])
html_out+='''<h2>8. 공개 자료와 이용 조건</h2>'''
html_out+=table(['자료','접근과 활용 범위','재배포·현재 상태'],[
    ['COCO 2017 Keypoints','공식 다운로드의 train/val 이미지와 person_keypoints 주석을 매핑할 수 있다. 주석은 CC BY 4.0','이미지 저작권은 원 소유자에게 있고 Flickr 조건 적용. 8관절을 기존 COCO 인덱스로 대응 가능. 이번 RGB 학습에 원본 데이터 미사용'],
    ['MPII Human Pose','공식 사이트에서 이미지 12.9 GB, 주석 12.5 MB 제공. 연구 목적으로 주석·코드 제공, Simplified BSD 표기','공식 사이트는 이미지 저작권 때문에 상업 이용을 금지한다고 명시. 이미지 재배포 권한 별도 확인. 원본 미사용'],
    ['WheelPose / UIW','MIT 저장소에서 Unity 생성기 제공. UIW 84개 공개 영상, 2,464장·16개 동작. 프로젝트의 Drive 링크로 접근','코드 MIT와 실제 이미지·Unity 구성 에셋 조건은 구분. UIW 이미지 재배포 허용 범위 미확인. 이번 합성은 자체 기하 사용'],
    ['MediaPipe / RTMPose-m','MediaPipe 0.10.21 배포 메타데이터와 MMPose 저장소 코드 Apache 2.0. 배포된 MediaPipe Heavy와 OpenMMLab body7 ONNX를 로컬에서 사용','body7 ONNX 패키지 내 개별 재배포 허용문 미확인. 원본 모델 재배포는 보류'],
    ['Mask R-CNN / ResNet-18','torchvision 공개 배포 가중치로 인물 검출, 전이학습과 Path 2 특징 추출. COCO·ImageNet 출처를 기록','torchvision은 사전 가중치가 데이터셋에 따른 별도 조건을 가질 수 있다고 명시. 상용·공개 재배포 권한 확정 전'],
    ['RTMW3D / MotionBERT','MMPose 및 MotionBERT 공식 저장소와 모델 문서에서 체크포인트·의존 관절 포맷 확인 경로 제공','두 저장소 코드 Apache 2.0. 최종 체크포인트별 학습 데이터 조건·재배포 범위는 미확인. 이번 실행에 미사용']])
html_out+='<p>'+ ' · '.join([link('COCO 이용 조건','https://cocodataset.org/dataset/termsofuse.htm'),link('MPII 다운로드·이용 조건','https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset/download'),link('WheelPose 코드·UIW','https://github.com/hilab-open-source/wheelpose'),link('MMPose','https://github.com/open-mmlab/mmpose'),link('MotionBERT의 3D 절차','https://github.com/Walter0807/MotionBERT/blob/main/docs/pose3d.md'),link('torchvision 가중치 조건','https://docs.pytorch.org/vision/stable/models.html'),link('PyTorch Blackwell 지원','https://pytorch.org/blog/pytorch-2-7/')])+'</p>'
html_out+=f'''<h2>검증 기록</h2><p>기존 파일럿의 좌표·주석으로 관절별 오차를 다시 계산해 보관 지표와 대조했다. 두 기준 어깨가 모두 보이는 프레임만 정규화했다. 실제 파일럿에서는 모든 모델이 20개 가시점에 유한 좌표를 냈다. 기존 36프레임 중 검출 규칙을 만족한 사람이 둘 이상인 프레임은 {sum(int(r['eligible_people'])>1 for r in boxes)}개다. 실제 인물 혼동 횟수는 독립 ID 주석이 없어 미측정이다. 합성 보류셋에서는 3D→2D 재투영을 검사했고 Hex 체크포인트는 독립 추론 명령으로 다시 열었다.</p>
<p>기존 행동 분류의 49구간, 11시간대, 기존 모델 결과 및 30개 라벨 정의는 지정한 원본 프로젝트에 있다. 새 결과의 파일별 설명, 시드·모델별 수치와 재현 명령은 함께 제공한 README와 실행 기록에서 확인할 수 있다.</p></main></html>'''
(root/'ACCESS_DANCE_HPM_Pose_Report.html').write_text(html_out,encoding='utf8')
