# motion_core — 기립·착석 공통 모션 형식

기립 안무와 착석 안무를 **같은 형식, 같은 후처리, 같은 특징**으로 다룹니다. 착석 모션은 하체(무릎·발목)를 분석에서 뺍니다. 데이터에는 그대로 남기므로, 나중에 두 모션을 비교하는 연구에도 쓸 수 있습니다.

## 형식 `<이름>.adm.npz` + `<이름>.adm.json`
| 항목 | 위치 | 기립 | 착석 |
|---|---|---|---|
| 3D 관절 (T,17,3) m, y 위, 골반 원점 | npz `xyz` | O | O |
| 2D 관절 (T,17,2) 이미지 정규화 좌표 | npz `xy` (새로 추출한 영상부터) | O | O |
| 시간 (T,) 초, 균일 격자 | npz `t` | O | O |
| 관절 신뢰도 (T,17) | npz `conf` | O | O |
| 측정 여부 (T,17) | npz `valid` | O | O |
| 분석에 쓰는 관절 | json `tracked` | 17개 전부 | 무릎·발목 제외 13개 |
| 음악·BPM·박자 | json `music` {title, bpm, offset_s, beat_times} | O | O |
| 행동 라벨 | json `labels` [{start,end,label}] | O | O |
| 의자 정보 | json `chair` {type, armrests…} | — | O |
| 처리 기록 | json `meta.post` | O | O |

관절 순서는 COCO-17(AIST++와 같음)입니다. MediaPipe 33점은 여기에 맞춰 옮깁니다.

## 후처리 (`postprocess`)
1. 신뢰도 0.5 미만인 점은 결측으로 처리합니다.
2. 단위를 m로 맞춥니다(cm 자동 감지).
3. 실제 프레임 시각을 기준으로 30fps 균일 격자에 맞춥니다.
4. 0.25초 이하의 짧은 공백은 선형 보간합니다. 더 긴 공백은 결측으로 남깁니다.
5. Savitzky–Golay 필터(0.2초)로 평활화합니다.
6. 좌표축을 맞춥니다:
   - 위쪽 = 골반에서 어깨 방향. 앉아 있어도 성립합니다.
   - 좌우 = 왼쪽 엉덩이에서 오른쪽 엉덩이 방향.
   - 원점 = 첫 프레임의 골반.

## 특징 (`features`, `summary`)
길이는 모두 어깨너비로 나눕니다.
- **각도:** 팔꿈치, 팔 들기, 몸통 기울기, 몸통 비틀림, 머리, 무릎, 고관절(착석에서는 무릎·고관절 NaN)
- **속도·가속도:** 관절별
- **관계:** 양손목 거리, 어깨 대비 손 높이, 뻗은 정도, 몸 가운데선을 넘는 교차, 손과 머리 사이 거리
- **움직임 범위:** 각 각도와 관계의 5~95% 범위
- **동작 템포:** 상체 속도의 자기상관으로 추정합니다. 음악 BPM의 절반이나 두 배로 나올 수 있습니다.
- **박자 정렬:** AIST++ Beat Align Score. 음악 박자마다 가장 가까운 "움직임 멈춤"까지의 거리로 계산하며, 1에 가까울수록 박자에 맞습니다.

## 사용
```powershell
cd C:\Users\smsmv\ACCESS-DANCE\final_project
python -m motion_core.tests
python -m motion_core build --mediapipe data\capture_keypoints\<이름>.npz --posture seated --chair wheelchair --bpm 120 --out data\motion\<이름> --viewer
python -m motion_core build --aist data\public_datasets\aistpp\keypoints3d\<시퀀스>.pkl --out data\motion\<시퀀스> --viewer
python -m motion_core summary data\motion\<이름>
```
- `python -m motion_core.tests`: 정답이 알려진 합성 데이터로 13개 항목을 확인합니다.
- `--viewer`를 붙이면 `<이름>.viewer.json`이 함께 생기고, `viewer\index.html`에서 엽니다. 왼쪽과 오른쪽 열기로 기립과 착석을 나란히 비교합니다.

## 알려진 한계
- MediaPipe world 좌표의 깊이(z)는 부정확합니다. 그래서 몸통 비틀림 값이 서 있기만 해도 20~30°로 나옵니다(UTD-MHAD a10 예시). 비틀림은 상대적인 변화만 해석합니다.
- 기존에 추출한 npz에는 2D 좌표가 없습니다. `capture_pipeline.py extract`로 새로 추출하는 영상부터 저장됩니다.
- 동작 템포는 음악 BPM이 아닙니다. 음악 박자는 `--bpm`과 `--offset`으로 직접 넣어야 합니다.

## 실시간(웹캠)과 영상 입력: 같은 엔진 (`stream.py`, `live.py`)
```powershell
python -m motion_core.live --source 0 --posture seated --chair wheelchair --labels "Clap,Arm Cross,Arm Raise,Neutral"
python -m motion_core.live --source data\capture_videos\X.mp4 --posture standing --record
python -m motion_core.live --replay data\capture_keypoints\X.npz --no-window --record    # 카메라·모델 없이 자체 점검
```
- 첫 번째 명령은 웹캠, 두 번째는 저장된 영상 파일을 입력으로 씁니다.
- **영상을 실시간처럼 분석하기** (웹캠 대신):
  - `--source X.mp4 --realtime`: 영상을 원래 속도로 재생하면서 분석합니다. 분석이 영상보다 느리면 밀린 프레임은 건너뛰고(`skipped` 카운트), 쌓아 두지 않습니다. 카메라와 같은 조건입니다. 결과 시각은 영상 시각이라 원본 영상과 맞춰 볼 수 있습니다. `--speed 0.5`로 느리게 재생할 수도 있습니다.
  - `--screen "left,top,width,height"` 또는 `--screen monitor1`: 화면의 일부(브라우저나 플레이어에서 재생 중인 영상)를 캡처해 분석합니다. `pip install mss`가 필요합니다.
    - 원본 프레임은 저장하지 않고 키포인트만 저장하는 것이 기본입니다. 원본까지 저장하려면 `--save-video`를 붙입니다.
    - 영상의 저작권은 원저작자에게 있으므로, 연구용 키포인트만 남깁니다.
  - `--source X.mp4`만 쓰면(`--realtime` 없음) 모든 프레임을 가능한 한 빨리 처리합니다. 오프라인 분석입니다.
- 실시간 후처리는 미래 프레임을 볼 수 없습니다. 그래서 오프라인 후처리와 다음이 다릅니다.
  - 평활화: Savitzky–Golay 대신 One-Euro 필터를 씁니다.
  - 짧은 공백(0.25초 이하): 마지막 값을 유지합니다.
  - 좌표축: 처음 1초 동안 보정한 뒤 고정합니다.
- 테스트 결과(합성 120 BPM 팔 동작, 1cm 잡음): 오프라인 대비 팔 각도 차이의 중앙값은 8°로, 필터 지연 때문입니다. 후처리는 프레임당 약 0.2ms입니다.
- 키:
  - `r`: 녹화 시작/정지
  - `p`: 기립/착석 전환(녹화 중이 아닐 때만)
  - `1~9`: 해당 라벨 구간 시작/끝
  - `q`: 종료
- 녹화하면 `data/live_sessions/<세션>/`에 다음이 저장됩니다.
  - `video.mp4`: 원본 프레임
  - `motion.adm.*`: 공통 형식, 후처리 완료
  - `motion_raw.adm.*`: 실시간 스트림 그대로
  - `perf.csv`: 프레임별 시간(capture / infer / post / total / 프레임 간격)
  - `session.json`: 중앙값 지연, 95퍼센타일 지연, 실효 fps, 누락 프레임 수
- 녹화 중 키보드로 붙인 라벨과 모델이 추정한 관절은 **검수 전에는 정답으로 쓰지 않습니다**(`status: unreviewed`).
- 새 모델(HPM-Pose 등)은 `live.py`의 `MediaPipeEstimator`와 같은 형태로 `name`, `infer(frame, t) -> (xyz17|None, conf17, xy17)`, `close()`를 구현해 추가합니다.
- 점검 결과(가짜 모델로 지연을 흉내 냄, 30fps 5초 영상):
  - 추론 60ms: 실시간 모드는 5.8초 만에 끝났고, 75프레임을 분석하고 74프레임을 건너뛰었습니다.
  - 추론 20ms: 건너뛴 프레임 없이 30fps를 유지했습니다.
  - 같은 조건의 오프라인 모드는 150프레임을 전부 처리했고 10초 걸렸습니다.
- **화면 캡처 모드는 이 환경에 화면이 없어 실행해 보지 못했습니다.**
- **PC에서 아직 웹캠과 MediaPipe로 실행해 보지 않았습니다.** 이 환경의 mediapipe 0.10.32에는 `mp.solutions`가 없어서, replay 모드로만 검증했습니다. PC 환경은 `capture_pipeline.py`와 같은 API를 씁니다.

## 독자 모델(HPM-Pose)을 함께 실행: `live.py --hpm-ckpt` (2026-12-12 갱신)
```powershell
$m  = "research_foundation\data_rebuild\pose_landmarker_full.task"
$ck = "research_foundation\data_rebuild\work\opstudy_20261211_v15\ckpt\FD_seed417\final.pt"
python -m motion_core.live --source data\capture_videos\X.mp4 --model $m --hpm-ckpt $ck --hpm-select track --record
python -m motion_core.live --screen "100,200,1280,720" --model $m --hpm-ckpt $ck --hpm-select track     # 화면에서 재생 중인 영상
python -m motion_core.live --source 0 --model $m --hpm-ckpt $ck --hpm-select track                       # 웹캠
```
- HPM-Pose는 **상체 8관절 2D** 모델이고 사람 위치(박스)는 MediaPipe에서 받습니다(자체 사람 검출 없음, RT-V15 미구현). 결과는 MediaPipe와 섞지 않습니다: 미리보기에서는 노란색, 저장은 `hpm_pose.npz`.
- `--hpm-select`
  - `top1`(기본): 모델이 가장 높게 본 지점 그대로.
  - `structure`: E-V26 구조 기반 선택(프레임별).
  - `track`: E-V30·31·32. 후보를 덩어리(모드)로 묶고, 추적하면서 그 사람의 팔 길이를 재서 불가능한 조합을 빼고, 양 손목이 "다가와서 붙은 것"인지 "갑자기 겹친 것"인지 구분합니다. 떨림 필터(이상치 억제 + One-Euro)가 자동으로 켜집니다.
- `track` 조절: `--hpm-kappa`(기본 4, 클수록 손 접촉을 더 유지하지만 잘못 붙는 경우도 늘어남), `--hpm-beta`(기본 10, 클수록 붙은 손을 빨리 놓음), `--hpm-no-limb`(팔 길이 보정 끔), `--hpm-filter none`, `--hpm-ckpt a.pt,b.pt,c.pt`(여러 체크포인트의 후보를 합침, 추론 시간은 개수만큼 증가), `--hpm-box upper`(실험: 상체만 확대해서 넣음, E-V33 예비).
- `hpm_pose.npz`: `xy`(선택된 좌표, **필터 전**), `xy_filtered`(필터 후), `pair_state`(손목 쌍: 0 떨어짐 / 1 붙음 / 2 중복 의심), `score`, `ms`. 좌표는 영상 크기 대비 0~1.
- 수치(UTD-MHAD, Kinect 기준, **개발 평가**): 좌우 맞음 top1 0.895 → track 0.963(시드 417) / 0.971(3시드 합침). 목표 0.98에는 못 미칩니다. 자세한 조건과 실패 기록은 `research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md`의 E-V30~E-V32, RT-V16.
- 여러 영상 일괄 실행과 Kinect 비교: `python -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 2 --hpm-ckpt $ck --hpm-select track --out data\live_sessions\<폴더>` 후 `research_foundation\data_rebuild\ev32_session_eval.py --sessions <폴더>`.

## Standing Group (단체 군무): `group.py`, `live.py --group` — **보존만 함, 2026-12-11부터 프로젝트 범위 밖**

> 단체 군무 관련 연구·개발은 중단했습니다. 코드와 테스트는 지우지 않고 남겨 두었고, 웹 Studio에서는 군무 기능을 끄고 기립 개인·착석 개인만 제공합니다.

- **추적:** 검출기가 돌려주는 사람 순서는 믿지 않습니다.
  - 상자 겹침, 관절 거리(몸 높이 단위), 크기 변화를 섞은 비용으로 헝가리안 매칭을 합니다. 웹은 비용이 작은 순서대로 고르는 greedy 매칭입니다.
  - 직전 속도로 다음 위치를 예측해서 서로 교차해도 ID가 유지됩니다.
  - 화면에서 2초 이내로 사라졌다 돌아오면 같은 ID를 이어 씁니다.
  - ID(P01…)는 세션 안에서만 쓰는 번호입니다. 얼굴이나 이름 정보는 쓰지도 저장하지도 않습니다.
- **형식:** `<이름>.group.json`과 사람별 `<이름>_P01.adm.*`로 저장합니다. 사람별 파일은 기존 단일 인물 `.adm`과 같아서 기존 도구가 그대로 읽습니다.
  - 그룹 파일에는 프레임 시각, 사람별 상자, 화면 기준 위치(엉덩이 중앙, 안 보이면 상자 아래 중앙), ID 이벤트(new/lost/found/ended), 좌표계 설명이 들어 있습니다.
  - 사람별 3D는 각자의 몸 기준 좌표입니다. 사람 사이 위치는 화면 좌표(0~1)와 몸 높이 단위로 나타냅니다. 실제 무대 거리가 아니며, 미터 단위로 재려면 카메라 보정이 필요합니다.
- **분석 (`analyse_group`):** 모두가 같은 안무를 춘다고 가정하지 않습니다.
  - 두 사람씩 비교합니다. 팔 각도와 손목 경로의 궤적 상관을 ±1초 시간차와 좌우 대칭까지 포함해 찾습니다.
  - 판정은 같은 동작 / 좌우 대칭 / 시간차(캐논 또는 늦은 시작) / 다른 동작 중 하나입니다.
  - 그 밖에: 동작 강조 시점의 차이, 대형 변화 시점(한 사람이라도 1초에 몸 높이 0.4 이상 이동한 구간), 대형 모양(가로 일렬, 세로 일렬, 면 대형), 이동 거리, 사람 사이 거리.
- **실행**
```powershell
# 모델 파일을 한 번만 받기 (MediaPipe Tasks)
#   https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
python -m motion_core.live --group 3 --model pose_landmarker_full.task --source data\capture_videos\<군무>.mp4 --realtime --record
python -m motion_core.live --group 3 --model pose_landmarker_full.task --source 0
python -m motion_core.live --replay-group a.npz b.npz c.npz --swap --no-window     # 모델 없이 자체 점검
```
- **검증한 것**
  - 합성 3인 테스트: A·B가 자리를 바꾸며 교차하고, C는 0.5초 동안 화면에서 사라지며, 검출 순서를 매 프레임 섞었습니다. 결과는 ID 교환 0건이었습니다. 0.3초 시간차, 좌우 대칭, 대형 변화도 모두 맞게 찾았습니다.
  - 실제 UTD-MHAD 키포인트로 만든 다인 재생에서는 같은 동작 쌍의 상관이 0.74~0.94, 다른 동작 쌍은 0.39~0.50이었습니다.
- **한계**
  - 같은 동작이라도 사람마다 속도가 다르면 상관이 낮게 나옵니다(a10 두 사람 0.46). 시간 늘이기 정렬(DTW)은 아직 없습니다.
  - 실제 군무 영상으로는 아직 검증하지 않았습니다.

## HPM-Phase (시간 정렬): `phase.py`, `phase_eval.py` — 개인 안무용
같은 동작을 다른 속도로 하면 프레임끼리 비교하는 상관은 낮게 나옵니다. DTW로 시간축을 맞춘 뒤 비교합니다.
- `python -m motion_core.phase 기준.adm 내것.adm [--mirror]` — 기준 안무와 내 움직임(또는 같은 음악의 기립·착석 안무)을
  **따로 된 값**으로 비교: 모양(시간 정렬 후), 그대로 비교, 원래 시간차(+면 늦음), 속도 비, 연습할 채널.
  시간 정렬은 비교용일 뿐이고 원래 타이밍 차이는 지우지 않습니다.
- `OnlineAligner`: 실시간(인과적) 정렬. 최대 ±1초 지연까지.
- 검증(UTD 실제 키포인트, 춤 아님): 0.8배 속도에서 상관 0.17 → DTW 모양 1.00, 정렬 오차 0.011 s. 같은 동작·다른 속도 쌍
  0.65 → 0.91. 독자 옵션(적응형 관절, 관계 채널, 신뢰도 가중, 동작 단계)은 각각 시험했고 통합하지 않았습니다.
  자세한 수치는 `research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md`.
