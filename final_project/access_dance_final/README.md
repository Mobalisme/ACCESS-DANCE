# ACCESS DANCE 기말 개발

착석 댄스의 상체 행동을 분류하기 위한 데이터 구축 단계다. 중간 과제에서 사용한 코드와 결과는 상위 프로젝트에 그대로 있고, 이 폴더에 새 라벨과 판독 기록을 저장한다.

## 라벨링 도구 실행

Python 3.10 이상과 NumPy가 필요하다. 현재 PC의 Conda `ai_ml_final` 환경에서 실행했다. 서버 주소는 `http://127.0.0.1:8765`다. 아래 명령은 `final_project`에서 실행한다.

```powershell
conda activate ai_ml_final
python -B .\access_dance_final\tools\annotate.py
```

Git 복제본은 영상 없이 관리한다. 분석용 MP4가 복제본의 `data/raw_videos/seated_choreo.mp4`에 없으면 기존 영상이 있는 프로젝트 루트를 지정한다. 영상은 원래 위치에서 읽는다. 시작 주소는 재생 준비가 끝나면 표시된다.

```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" run -n ai_ml_final --no-capture-output python -B .\access_dance_final\tools\annotate.py --video-root 'C:\Users\smsmv\AI_ML_UnityProject\AI_ML_Python_Final\final_project'
```

기존 클립의 MPEG-4 Part 2 코덱은 Chrome에서 재생되지 않아, 처음 실행 시 OpenCV로 프레임 수와 FPS를 유지한 무음 WebM 사본을 시스템 임시 폴더에 만든다. 원본과 Git 저장소에는 영상 파일을 쓰지 않는다. 브라우저에서 바로 재생되는 영상은 `playback_conversion`을 비워 등록한다.

1. 등록 영상에서 클립을 골라 재생하거나 시간 막대, 프레임 번호, ±1 버튼으로 이동한다. 저장된 구간을 누르면 첫 프레임으로 간다.
2. 시작점에서 **현재를 시작**, 마지막 포함 프레임에서 **현재까지 포함**을 누른다. 저장 범위는 `[start_frame, end_frame)`이다.
3. 주 행동과 필요한 보조 행동, 수행자 기준 좌우, 방향, 범위, 속도, 판독 확신, 가림, 관절 품질을 기록한다. 분명한 구간은 확인 완료로, 모호하거나 인물이 바뀐 부분은 검토 필요로 남긴다. Neutral과 Transition은 보조 라벨과 함께 부여할 수 없다.
4. **구간 저장**은 이 폴더의 `annotations/annotations.csv`에 반영된다. **저장본 다시 열기**로 디스크의 기록을 가져오고, 필요하면 CSV·JSON으로 내보낸다. `구간 삭제`는 선택한 작업본에만 적용된다. 같은 파일을 다른 탭에서 바꾼 경우 다시 불러오라는 메시지가 표시된다.

3D 화면은 드래그 또는 방향키로 돌린다. 2D와 3D가 동시에 있는 프레임에서는 같은 재추출 관절 쌍을 표시한다. 다른 프레임에서는 기존 원본 3D 추정 좌표를 표시하고 2D 관절이 없다고 표시한다. 신뢰도 0.5 미만인 관절을 숨기며 결측 좌표를 0으로 채우지 않는다. 영상 프레임 번호는 이 클립의 0 기준 번호와 등록 FPS를 사용한다. 가변 프레임레이트 영상의 정확한 검토에는 상수 프레임레이트 변환 또는 별도의 프레임 타임스탬프 매핑이 필요하다.

등록 영상은 `dataset/videos.csv`에 한 줄씩 추가한다. 파일 경로는 프로젝트 루트 기준이며 `--video-root`는 영상 경로에만 적용된다. 관절 파일이 없는 새 영상은 두 관절 경로를 비워 먼저 수동으로 기록할 수 있다. 현재 추론·재추출을 자동 실행하지 않는다. 입력 관절 배열 형식은 아래 기존 파일과 동일하다.

## 기존 코드와 입력·출력

| 경로 | 확인한 역할과 의존 관계 |
|---|---|
| `../scripts/access_dance_01_extract.py` | 영상 파일 또는 URL을 받아 길이와 FPS를 검사한다. 교수님 `p1_create_raw_keypoints.py`의 MediaPipe Pose를 실행해 33개 추정 3D 관절·가시성이 있는 `raw_keypoints.npz`와 `source.json`을 쓴다. |
| `../scripts/access_dance_02_postprocess.py` | 원본 좌표와 메타데이터를 읽고 교수님 `p1_2_post_processing.py`의 높이 보정, 5프레임 중심 평활화, 어깨 기준 정규화 비교를 수행한다. `comparison.npz`에 원본 A, 높이 보정 B, B의 평활화 C, 상대·스케일 좌표 D, D의 평활화 E를 남긴다. |
| `../scripts/access_dance_03_compare.py` | 01의 판독 함수를 재사용해 영상·원본·보정 좌표를 비교한다. 같은 프레임 시각화, 평활화 수치, 가림 모사·격자·손목 경로 결과를 만든다. |
| `../scripts/access_dance_04_gru.py` | 기존 수동 구간과 관절 프레임을 결합해 시퀀스 데이터셋을 만들고 GRU 학습·예측 및 지표를 저장한다. |
| `../scripts/access_dance_05_spatial.py` | 04 데이터셋·시간 모델을 재사용해 Square CNN과 학습 가능한 7셀 Hex 연산을 비교한다. |
| `../scripts/access_dance_06_depth.py` | 04·05를 재사용해 국소 격자와 깊이 단면을 추가하고 격자 내 포착률을 점검한다. |
| `../scripts/access_dance_07_particles.py` | 04·06을 재사용해 입자 후보와 학습 가중치를 적용한다. 모델별 결과, 예측과 입자 분포를 저장한다. |
| `../research_foundation/motion_labels_v3` | `segments.csv`는 기존 평가·검토 구간이다. `extract_pose.py`가 선택 구간을 재추출해 `reextracted_pose.npz`에 픽셀 기반 평면 좌표와 추정 3D 좌표를 넣는다. 고정 ROI와 위치 검사는 대상 유지 보조 수단이다. |
| `../research_foundation/hpm_v2` | V1·V2 비교, 원본·공간·관계 경로, 합성 깊이 후보 평가, 예측과 혼동행렬을 보관한다. |
| `../research_foundation/hpm_v3` | V2 후보 은행과 이전 평가 코드를 재사용해 연속 Hex, 시간 순위, 잔차 분류를 구현한다. `run/`의 점수, 예측, 시각화 및 위치·공유 분석을 보관한다. |
| `../research_foundation/hpm_v4` | 학습형 공간·입자·관계 연산과 GRU 비교, 영상 프레임·중간 추론 시각화 및 독립 평가 진입점이 있다. 저장된 실험은 단일 영상 49구간 평가이며 독립 결과는 비어 있다. |
| `../analysis`, `../data` | 기존 `raw_keypoints.npz`, `comparison.npz`, 추적 품질·후처리 분석을 유지한다. 12개 연구 라벨 원본은 `../research_foundation/motion_labels_v2/label_definitions.csv`에 있다. |

이 PC에서 확인한 실행 환경은 Python 3.10.22다. `ai_ml_final`에 NumPy 1.26.4와 MediaPipe 0.10.21이 있고 OpenCV의 `cv2` 모듈로 영상을 열었다. `mnist` 환경에서 PyTorch 2.14.1을 확인했다. 기존 `environment.yml`에는 PyTorch가 명시되어 있지 않다. 이 Git 복제본은 원본 영상과 `.pt` 가중치를 제외한 상태여서 체크포인트를 요구하는 재현에는 기존 프로젝트의 해당 가중치가 필요하다.

## 데이터 현황과 다음 확보 순서

[라벨 정의](annotations/label_definitions.csv)의 00~11은 기존 연구 ID와 이름을 그대로 유지한다. [클래스별 현황](report/coverage.csv)은 구간 수와 원본 녹화 세션 수를 각각 센다. 한 영상에서 반복한 동작은 녹화 한 건으로 센다. 확인된 9개 행동은 각 1건, 나머지 21개 행동은 각 0건이다. Arm Circle·Torso Twist·Transition은 검토 후보가 있다. 나머지 신규 18개는 이 자료에서 별도로 확인한 구간이 없다.

[추적 품질 기록](report/legacy_audit.json)의 5,048프레임 중 기존 3D 추정치에서 손목 한쪽 이상 가시성이 0.5 미만인 프레임은 1,332개, 양쪽 모두 낮은 프레임은 654개다. 이 비율은 가시성 지표이며 사람이 확인한 가림 또는 오추적 비율과는 다르다. 49개 기존 평가 구간의 690개 프레임에는 재추출 2D가 있다. 새 행동 확정에는 영상 판독이 필요하다.

대표 구간마다 시작·중간·마지막 프레임을 대조했다. Arm Cross의 V3_43에서는 팔이 몸 앞을 가로지르고, Clap의 V3_31에서는 양손이 가까워진다. Arm Circle 후보 V3_40은 손의 완전한 원형 궤적이 불분명하고, Torso Twist 후보 V3_18은 팔 들기와 회전이 함께 나타난다. Transition 후보 V3_16은 몸통 기울기와 팔 자세의 경계를 다시 봐야 한다. 대표 프레임 검토로 새 라벨을 확정하지 않았다.

1. Arm Circle·Torso Twist·Transition을 구별할 수 있는 정면·사선 영상과 Forward Reach·Arm Cross·Clap·Side Lean을 구별할 수 있는 측면 또는 사선 영상을 우선 확보한다.
2. 팔꿈치·어깨·몸통·머리 변형은 한 번에 한 행동을 하는 촬영과 복합 안무를 함께 확보한다. 손 펼치기·주먹·검지 가리키기·전완/손목 회전은 손가락과 손바닥이 보이는 영상이 필요하다.
3. 확인된 행동은 각각 4개, 미확보 행동은 각각 5개의 추가 독립 녹화가 있어야 5건 기준을 충족한다. 한 영상에 서로 다른 여러 행동을 포함할 수 있다. 녹화 세션과 수행자가 분할에 겹치지 않게 하고, 직접 촬영한 Test A와 연속 착석 안무 Test B는 개발과 분리한다.
4. 추가 라벨을 검토한 뒤 Baseline MLP와 Joint Relationship MLP를 같은 분할에서 먼저 돌리고, 이후 Hard Hex·Continuous Hex와 HPM을 비교한다. 정답을 확인한 사람이 승인한 구간을 학습 대상으로 쓴다.

[저장된 비교 성능](report/legacy_metrics.csv)을 다시 읽어 정리했다. V1 24.5%, V2 42.9%, 관계 MLP 53.1%, V3 Hard/Continuous 보완 각각 55.1%, 통합 고정 53.1%, 공동 학습 49.0%다. V2 Macro F1은 0.376722…로 0.377에 해당한다. `hpm_v4` 폴더의 HPM+GRU는 반전 여부와 관계없이 12/49이며 조건별 Macro F1은 다르다. 이 점수는 독립 평가로 사용하지 않는다.

## 실행 검증

[실제 실행 화면](report/labeler_workspace.png)은 기존 영상 3,543프레임의 2D 오버레이와 3D 관절을 보여 준다. Chrome에서 실제 영상 재생과 정지, 0.5배속, 프레임 이동, 3D 시점 변경·초기화, 주·보조 행동 저장, 새로고침 후 재열기, 수정·삭제, CSV·JSON 내보내기를 확인했다. 2D가 있는 3,543프레임과 없는 100프레임도 대조했다. 임시 테스트 라벨은 검증 사본에서만 사용했다.

## 새로 작성한 파일

- `annotations/label_definitions.csv`, `annotations/annotations.csv` 및 `dataset/videos.csv`
- `tools/annotate.py`, `tools/playback.py`, `tools/audit.py`, `visualization/index.html`, `visualization/style.css`, `visualization/app.js`
- `report/coverage.csv`, `report/legacy_metrics.csv`, `report/legacy_audit.json`

현황은 `python -B .\access_dance_final\tools\audit.py`로 현재 라벨에 맞춰 갱신한다. 이번 단계에서는 기존 학습 코드와 중간 PDF를 보존했다. 30개 라벨 재학습, 신규 영상 확보, 손·얼굴 관절 재추출과 대상 인물 추적, 모델 예측 자막, 독립 평가와 기말 보고서는 데이터 확보 이후에 수행한다.

## 팔꿈치와 세부 관절

[관절 분석 기록](report/joint_analysis.md)과 [30개 행동의 관절 판독 기준](annotations/label_joint_rules.csv)을 참고한다. 라벨링 화면의 **팔 관절 분석**에서 좌우 각도·펴짐 비율·각속도, 상완·전완 방향과 몸통 기준 위치를 확인할 수 있다. **어깨·팔꿈치·손목 좌표**를 펼치면 동기화한 2D, 화면에 표시한 3D, 기존 분석의 A와 C를 구분해 보여 준다. **프레임 특징 CSV**는 자동 계산 값과 가시성·유효 마스크를 내보낸다.

구간 편집의 **팔·손 세부 속성**에 사람이 확인한 자세만 기록한다. 기존 CSV는 빈 새 항목을 자동으로 읽고 처음 저장할 때 새 열을 추가한다. 기존 행동 ID와 라벨 정의 파일은 보존한다. 개발 검토에 쓴 거울 영상과 그 분석 이미지는 로컬에서 따로 관리한다. 첨부 파일 검산은 `python -B tools/joint_pilot.py VIDEO OUTPUT --images PHOTO_A PHOTO_B --probe-hands`와 `python -B tools/render_joint_pilot.py VIDEO OUTPUT`로 실행할 수 있다.
