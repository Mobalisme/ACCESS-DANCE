# ACCESS DANCE
### AI 기반 접근 가능한 안무 분석 및 학습 시스템
**AI & Machine Learning · Final Project · 2026.12.20**

ACCESS DANCE는 서로 다른 신체 움직임 조건에서도 춤을 분석하고 표현할 수 있도록, 영상에서 관절의 위치와 관계, 동작의 시간적 특징을 추출하는 AI 연구 프로젝트이다. 기립 개인 안무와 착석 개인 안무를 각각 분석하고, 장기적으로는 원래 안무의 리듬·방향·강도·표현을 보존하면서 개인에게 적합한 움직임으로 재해석하는 것을 목표로 한다.

**이번 기말 제출의 핵심은 직접 촬영한 착석 영상의 4종 행동 인식, 교수님이 제공한 MLP와 개선 모델의 실험 비교, 그리고 학습에 쓰지 않은 기립·착석 영상의 평가이다.** 독자 관절 추정(HPM-Pose), 실시간 추적, 시간 정렬, 웹 Studio는 별도의 연구 트랙이다. 30개 전체 행동 라벨과 기립→착석 자동 변환은 확장 연구 범위이며, 30클래스 분류기가 완성됐다는 의미는 아니다.

- [빠른 실행 및 재현 방법](#빠른-실행-및-재현-방법)
- [최종 행동 인식 결과](#최종-행동-인식-결과)
- [전체 연구 구조](#전체-연구-구조)
- [데이터와 라벨](#데이터와-라벨)
- [모델과 실험 과정](#모델과-실험-과정)
- [독자 AI 연구](#독자-ai-연구)
- [실시간 Studio](#실시간-studio)
- [실패 분석과 한계](#실패-분석과-한계)
- [저장소 구조 및 연구 기록](#저장소-구조-및-연구-기록)

## 빠른 실행 및 재현 방법

### 1. 환경 설치

최종 행동 분류 파이프라인은 **Python 3.10**과 [requirements.txt](requirements.txt)를 기준으로 구성했다. 학습과 평가는 CPU에서 실행할 수 있으며 별도의 GPU가 필요하지 않다.

```bash
git clone https://github.com/Mobalisme/ACCESS-DANCE.git
cd ACCESS-DANCE

# Python 3.10 환경에서 실행 (필요하면 별도 가상환경 생성)
python --version
python -m pip install -r requirements.txt
cd final_project
```

아래 단계의 명령은 모두 `final_project/`를 현재 작업 디렉터리로 사용한다. 원본 및 데모 MP4는 GitHub에 포함하지 않으며, 공개된 관절 파일과 학습된 모델로 평가를 재현하도록 구성했다.

### 2. 저장된 모델로 평가 재현 (원본 영상 불필요)

```bash
python final_pipeline/s4_test.py --session 20261220_B
```

저장소의 [학습 모델 9개](final_project/final_pipeline/models/)와 [테스트 관절 파일](final_project/data/own_keypoints/20261220_B/)을 사용한다. 착석·기립 테스트의 정확도, Macro F1, 혼동 행렬, 시간별 예측 및 확신도를 `results_final/test/`에 생성한다. 원본 영상이나 카메라 없이 이 단계를 실행할 수 있다.

### 3. 검증 실험과 모델 재학습

```bash
# E-S1~S5: 동일 영상 단위 5겹 분할에서 기준 모델과 입력/구조 변경 비교
python final_pipeline/s2_compare.py --session 20261220_A

# E-S6: 동일한 창 중심에서 1초/2초 시간 범위 비교
python final_pipeline/s2_compare.py --session 20261220_A --models rel hpmrel --span 1.0 --margin 1.0 --tag cv_span_1.0
python final_pipeline/s2_compare.py --session 20261220_A --models rel hpmrel --span 2.0 --margin 1.0 --tag cv_span_2.0

# 선택한 모델들을 묶음 A 전체에서 학습 (각 3개 시드)
python final_pipeline/s3_train.py --session 20261220_A
python final_pipeline/s4_test.py --session 20261220_B
```

**통제 실험 E-S1b:** `s2_compare.py`의 기본 실행에는 `raw33` 조건이 들어 있다. 교수님 ActionMLP와 같은 원좌표 33관절에, 개선 모델과 같은 학습 방식(1초를 30스텝으로 재표본화, 특징별 표준화, batch 32)만 적용한 조건이다. 검증 정확도는 61.7%(시드별 61.3 / 61.7 / 62.2%)로 ActionMLP의 65.2%보다 높지 않았다. 따라서 그 뒤의 향상(몸통 기준 좌표 76.5%, 관계 특징 88.3%)은 학습 방식이 아니라 입력 표현에서 온 것으로 본다. 결과: [cv_results.json](final_project/results_final/cv/cv_results.json)의 `raw33`, [혼동 행렬](final_project/results_final/cv/confusion_raw33.png).

`s2`는 검증 결과를, `s3`는 모델 파일을, `s4`는 테스트 결과를 다시 작성한다. 기존 제출 결과를 보존하려면 별도로 복제한 작업 폴더에서 실행한다. 모델 선택과 설정 결정에는 테스트 묶음 B를 사용하지 않는다.

### 4. 원본 영상이 있는 경우의 추출·데모

직접 촬영 도구 `own_capture.py`로 저장한 MP4, 클립별 JSON 및 `clips.csv`가 로컬에 있는 경우에만 실행한다.

```bash
# 원본 영상 → 33개 관절의 추정 3D 좌표 및 시간 라벨
python final_pipeline/s1_extract.py --sessions 20261220_A 20261220_B

# 테스트 예측을 생성한 뒤 원본 영상 옆에 행동 라벨/클래스별 확률/정오를 표시
python final_pipeline/s4_test.py --session 20261220_B
python final_pipeline/s5_demo.py --session 20261220_B --clip B04_test_seated_t1 --model final
```

- 착석 원본 영상의 로컬 위치: `data/own_recordings/20261220_B/B04_test_seated_t1.mp4`
- 데모 출력: `results_final/demo/`
- 원본 영상과 데모 영상은 공개 레포에서 제외한다. 원본 영상이 없는 평가자는 2~3단계를 이용한다.
- `s5_demo.py`는 학습에 사용하지 않은 착석 테스트 영상에서 화면이 동작을 지시한 19개 구간(4클래스 16개 + 클래스 밖 3개)을 원래 순서대로 이어 붙이고, `s4`가 저장한 예측(`windows.csv`)을 그대로 표시한다(약 1분 44초). 구간 사이의 대기 시간만 잘라 낸다.
- E-class에 제출한 데모 영상은 같은 원본 영상과 같은 저장 예측을 150초 전체 길이로 표시한 것이며, 화면 배치는 `s5_demo.py`의 출력과 다르다.
- 데모는 오프라인 시각화이다. 실시간 웹캠 분류의 성능 측정과는 구분한다.

### 5. 기존 수업 코드와 최종 파이프라인 대응

| 단계 | 코드 | 역할 | 수업 코드 대응 |
|---|---|---|---|
| s1 | [s1_extract.py](final_project/final_pipeline/s1_extract.py) | 영상에서 MediaPipe 3D 관절, 프레임 시각 및 라벨 추출 | p1 |
| 공통 처리 | [common.py](final_project/final_pipeline/common.py) | 영상 단위 창 분할, 시간 정규화, 관계 특징, 모델 | p1_2, p2 |
| s2 | [s2_compare.py](final_project/final_pipeline/s2_compare.py) | 5겹 검증 및 조건 비교 | p3 |
| s3 | [s3_train.py](final_project/final_pipeline/s3_train.py) | 선택된 모델 학습 및 가중치 저장 | p3 |
| s4 | [s4_test.py](final_project/final_pipeline/s4_test.py) | 별도 테스트 영상의 분류 평가 | p4 |
| s5 | [s5_demo.py](final_project/final_pipeline/s5_demo.py) | 테스트 영상의 예측 시각화 | p4 |

전체 재실행 순서: `s1 → s2 → s3 → s4 → s5`. 영상 없이 재현할 때는 `s2 → s3 → s4` 또는 저장 모델로 `s4`만 실행한다. 기존 제출 기록에는 Python 3.10.22 / PyTorch 2.8.0 / NumPy 1.26.4와 Python 3.13 / PyTorch 2.16 / NumPy 2.5 환경에서 저장 모델의 예측이 일치한 것으로 기록되어 있다. 재학습 결과는 버전과 실행 환경에 따라 달라질 수 있다.

## 최종 행동 인식 결과

### 시간 창 단위 정확도 및 Macro F1

| 모델 | 검증 정확도 | 착석 테스트 정확도 | 착석 Macro F1 | 기립 테스트 정확도 | 기립 Macro F1 |
|---|---:|---:|---:|---:|---:|
| 교수님 ActionMLP | 65.2% | 26.0% | 0.287 | 51.0% | 0.443 |
| **관계 특징 MLP (최종 제출 모델)** | 90.0% | 76.9% | 0.765 | **95.2%** | **0.947** |
| HPM-Rel (독자 관계 모델, 비교용) | **90.5%** | **88.5%** | **0.879** | 94.2% | 0.938 |

### 독립 촬영 세션 B의 동작 구간 단위 결과

| 모델 | 착석 (16구간) | 기립 (16구간) |
|---|---:|---:|
| ActionMLP | 3/16 (18.75%) | 10/16 (62.5%) |
| **관계 특징 MLP** | 14/16 (87.5%) | 15/16 (93.75%) |
| HPM-Rel | 14/16 (87.5%) | 16/16 (100%) |

- 검증은 세션 A의 영상 단위 5겹 교차 검증이다. 1초 기준 실험의 230개 창과 2초 실험의 190개 창은 평가 대상 수가 다르므로, 검증 표의 65.2%와 90.0%를 단일 요소만 바꾼 완전 통제 실험으로 해석하지 않는다. 학습 방식의 영향은 통제 실험 E-S1b(원좌표 + 같은 학습 방식 = 61.7%)로 따로 확인했다.
- 테스트는 **같은 날의 별도 촬영 세션**에서 얻은 영상 2편이다. 각 영상의 16개 목표 구간에 포함된 동일한 104개 채점 대상 창으로 세 모델을 비교했다. 클래스 밖 동작과 전환 구간은 별도 진단으로 보고하며 정확도에 넣지 않았다.
- 결과는 시드 0·1·2에서 학습한 세 모델의 확률 평균으로 산출했다.
- 관계 특징 MLP를 테스트 전에 최종 모델로 확정했다. 동일 190개 창의 2초 검증에서 관계 특징 MLP의 개별 시드 평균/표준편차(88.77% ± 0.66%p), HPM-Rel(82.63% ± 5.59%p)을 함께 보면 모델 안정성의 차이도 확인할 수 있다. HPM-Rel의 3시드 앙상블 검증 정확도는 90.5%였다. 테스트에서 드러난 HPM-Rel의 강점을 기록하되 최종 모델을 사후 교체하지 않았다.
- 표의 성능은 4종 행동 분류 정확도이다. HPM-Pose 관절 위치 정확도와 다른 지표이며, 새로운 사용자의 실제 휠체어 안무 정확도로 일반화할 수 없다.

결과 원본: [5겹 검증](final_project/results_final/cv/cv_results.json) · [동일 중심 1초](final_project/results_final/cv_span_1.0/cv_results.json) · [동일 중심 2초](final_project/results_final/cv_span_2.0/cv_results.json) · [착석 테스트 JSON](final_project/results_final/test/B04_test_seated_t1/test_results.json) · [기립 테스트 JSON](final_project/results_final/test/B02_test_standing_t1/test_results.json)

### 혼동 행렬 및 시각화

| 착석 테스트 — 기준 MLP | 착석 테스트 — 최종 관계 특징 MLP |
|---|---|
| ![착석 테스트 기준 MLP 혼동 행렬](final_project/results_final/test/B04_test_seated_t1/confusion_baseline.png) | ![착석 테스트 최종 모델 혼동 행렬](final_project/results_final/test/B04_test_seated_t1/confusion_final.png) |

[착석 테스트 시간별 예측](final_project/results_final/test/B04_test_seated_t1/timeline.png) · [기립 테스트 시간별 예측](final_project/results_final/test/B02_test_standing_t1/timeline.png) · [HPM-Rel 착석 테스트 혼동 행렬](final_project/results_final/test/B04_test_seated_t1/confusion_hpmrel.png)

## 전체 연구 구조

```text
입력: 영상 파일 / 웹캠 / 사용자 승인 화면 공유
                         │
          ┌──────────────┴──────────────┐
          │                             │
 MediaPipe 추정 관절              HPM-Pose (독자 2D 연구)
          │                             │
          │                       HPM-Live / Evidence
          │                       관절 후보 선택·추적
          ▼
  몸 기준 좌표·관계 특징·시간 정규화
          │
          ├── ActionMLP / Relation MLP / HPM-Rel : 행동 분류 연구
          ├── HPM-Phase                         : 안무 시간 정렬 연구
          └── ACCESS DANCE Studio / motion_core  : 분석·시각화·연습 프로토타입

향후 연구: 기립·착석 대응 모션 + 사용자 움직임 조건 → HPM-Translate
```

| 연구 영역 | 목표 | 현재 연구 상태 |
|---|---|---|
| HPM-Pose / HPM-Net | 이미지 특징과 관절 후보 탐색을 연구하는 독자 모델 | 상체 8관절 2D 모델 및 개발/독립 정지 영상 평가 기록 |
| HPM-Evidence / HPM-Live | 후보 선택, 좌우 혼동, 접촉, 움직임 연속성 개선 | 구조·시간 기반 후보 선택, 추적 및 필터 실험 |
| HPM-Rel | 신체 중심 좌표·관절 간 관계를 이용한 행동 분류 | 7클래스 공개 데이터 사전 연구 및 4클래스 자체 데이터 비교 |
| HPM-Phase | 다른 속도의 같은 움직임 비교, 시간 지연 분석 | DTW 및 실시간 정렬 기초 검증 |
| ACCESS DANCE Studio | 영상·웹캠·화면 공유를 활용한 분석과 시각화 | MediaPipe 기반 웹 프로토타입, 화면 공유 실측 기록 |
| HPM-Translate | 기립 안무를 착석·휠체어 안무로 재해석 | 후속 연구 설계. 자동 변환 모델 검증은 미완료 |

**기말 최종 분류기는 MediaPipe 관절을 입력으로 사용한다.** HPM-Pose의 독자 추정 결과를 최종 분류기에 통합해 성능을 검증한 것으로 주장하지 않는다. 현재 독자 자세 추정 모델은 사람 영역을 외부 모델에서 받는 상체 8관절 2D 연구이며, 웹 Studio의 3D 관절 추출 엔진과 동일하지 않다. 군무는 현재 연구 범위에서 제외하고 기존 실험 코드는 보존한다.

## 데이터와 라벨

### 직접 촬영 데이터 (2026-12-20)

| 구분 | 영상 수 | 내용 | 분할 |
|---|---:|---|---|
| 세션 A | 20 | 착석 4개 클래스 × 서로 다른 촬영 5편 | 영상 단위 학습·검증 |
| 세션 B | 2 | 기립 150초 + 착석 150초 연속 영상 | 테스트 전용 |

같은 영상에서 잘라낸 시간 창을 학습과 검증으로 나누지 않았다. 5겹 검증에서 매 fold마다 클래스별 영상 한 편씩(4편)을 보류하고 나머지 16편으로 학습한다. 최종 모델은 세션 A 전체를 이용해 학습하고 세션 B는 별도 평가에만 사용한다. 두 세션은 같은 수행자(P01)의 촬영이므로 사람 단위 독립 평가는 아니다.

촬영 프로그램은 보통·느리고 크게·빠르고 작게·몸 방향 변화 등의 방식으로 동작을 요구하며, Arm Raise는 양팔/한팔/번갈아 수행, Neutral은 정지/고개 움직임/자세 변화 등의 변형을 사용한다.

- [세션 A 관절 데이터 및 라벨](final_project/data/own_keypoints/20261220_A/)
- [세션 B 관절 데이터 및 라벨](final_project/data/own_keypoints/20261220_B/)
- [촬영 도구](final_project/research_foundation/data_rebuild/own_capture.py)

관절은 MediaPipe Pose의 33개 추정 3D world landmark를 기반으로 저장한다. `npz`에는 프레임 번호, 관절 ID, 좌표, 가시성, 이미지 좌표 및 프레임 시각이 포함된다. `labels.csv`의 행동 시간은 프로그램이 화면에 지시한 구간(**scripted / prompt times**)이다. 모든 프레임의 실제 행동을 수동 판독한 정답이 아니라는 한계를 반영하여, 반응 시간 0.5초를 제외하고 시간 창 전체가 목표 구간 안에 들어오는 경우만 평가한다.

### 최종 분류 클래스

| 라벨 | 정의 |
|---|---|
| Clap | 가슴 앞에서 양손을 모아 접촉한 뒤 분리 (박수) |
| Arm Cross | 몸 앞에서 양팔을 X자로 교차했다 푸는 동작 |
| Arm Raise | 팔을 위로 올렸다 내리는 지정 동작 구간 |
| Neutral | 목표 동작 없이 편하게 유지하거나 작은 자세 변화 |

클래스 밖 동작(Side Reach, Arm Wave, Torso Twist)은 세션 B에서 추가 진단한다. 4클래스 softmax 모델은 이 동작들 또한 네 클래스 중 하나로 예측하므로, 미학습 행동을 거절할 수 있는 분류기는 아니다.

### 확장 연구용 30개 행동 카탈로그

기말 4클래스와 별개로 기존 12개 행동을 30개로 확장했으며, 전체 목록과 판독 규칙을 저장한다.

| 분류 | 라벨 |
|---|---|
| 팔 (10) | Arm Raise, Arm Lower, Side Reach, Forward Reach, Arm Cross, Arm Circle, Arm Wave, Arm Sweep, Diagonal Reach, Backward Reach |
| 팔꿈치 (2) | Elbow Flex, Elbow Extend |
| 전완·손목 (2) | Forearm Roll, Wrist Wave |
| 어깨 (2) | Shoulder Shrug, Shoulder Roll |
| 몸통 (5) | Torso Twist, Side Lean, Forward Lean, Backward Lean, Torso Bounce |
| 머리 (3) | Head Nod, Head Turn, Head Tilt |
| 손 (4) | Clap, Hand Open, Hand Close, Finger Point |
| 상태 (2) | Neutral, Transition |

[30개 라벨 정의](final_project/standard_capture/catalog_30.json) · [행동별 관절 판독·경계 기준](final_project/access_dance_final/annotations/label_definitions.csv) · [표준 촬영 계획](final_project/standard_capture/shot_list.csv)

이 카탈로그 전체를 학습하고 검증한 상태는 아니다. 손가락과 전완 회전처럼 세분화된 행동은 추가 손 랜드마크와 가시성 검증이 필요하다.

### 데이터 출처 및 관리

- 최종 4클래스: 본인 직접 촬영(2026-12-20), 웹캠. 세션은 P01이라는 코드로 관리한다.
- 사전 행동 인식 연구: [UTD-MHAD](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html). 최종 세션 A·B 모델의 학습 데이터에는 넣지 않았다.
- 독자 관절 추정 연구: COCO, UIW, UTD, 기타 연구 데이터. 사용 범위와 각 평가 조건은 [데이터 상태 기록](final_project/research_foundation/data_rebuild/audit_20261209/DATASETS_STATUS_20261209.md) 및 실험 기록을 참고한다.
- 원본 영상 및 데모 영상은 GitHub에 업로드하지 않는다. 외부 영상의 사용 허락과 데이터셋 이용 범위를 별도로 확인하며, 연구용 관절 데이터의 공개나 재사용이 원본 영상 또는 배포용 학습에 대한 허락을 의미하지 않는다.

## 모델과 실험 과정

### 입력 표현 및 모델 구조

| 모델 | 시간 창 및 입력 | 구조 |
|---|---|---|
| Baseline | 30개 연속 프레임, 33×3 좌표: (30, 99) | 교수님 ActionMLP (Flatten → Linear 128 → ReLU → Linear 64 → ReLU → Linear 4) |
| Relation MLP | 2초를 30스텝으로 재표본화, 46개 특징: (30, 46) | 동일 MLP 층 구성, 입력 표준화, 4개 출력 |
| HPM-Rel | 몸통 좌표계의 13관절: (30, 13, 3), 2초 | 관절쌍 관계 임베딩, 정적 게이트, 평활 접근·분리 속도, 시간 합성곱, 4개 출력 |

관계 특징은 양손목 사이 거리, 손목·팔꿈치의 좌우 관계, 팔꿈치 각도, 전완 방향, 몸통 기준 좌표와 시간에 따른 변화량 등으로 구성된다. 23개 특징에 시간 차분 23개를 추가하여 46차원의 입력으로 사용한다. 몸통 좌표계는 어깨 방향과 골반 대비 상체 방향을 이용하며 어깨너비로 스케일을 정규화한다.

HPM-Rel은 13개 상체 관절에 몸통 기준 원점을 더한 14개 노드에서 91개 쌍의 상대 방향·거리·거리 변화율을 계산한다. 이 관계를 공유 MLP로 임베딩하고 관계별 게이트와 시간 합성곱을 거쳐 분류한다. 최종 비교에 사용한 HPM-Rel 변형은 정적 게이트와 평활 거리 변화율을 사용한다.

학습: Adam, 학습률 0.001, 30 epoch, Cross Entropy를 기본으로 한다. 기준 MLP batch size는 16, 관계 특징 MLP와 HPM-Rel은 32이며 관계 MLP의 표준화 통계는 학습 데이터에서만 계산한다. HPM-Rel은 게이트 정규화 항을 추가한다. 이는 입력이나 구조만 바꾼 완전 통제 비교가 아니라 입력 표현·학습 설정을 함께 발전시킨 모델 비교이며, 각각의 독립 기여를 추가로 분리할 필요가 있다.

코드: [교수님 ActionMLP](final_project/scripts/p3_train_mlp.py) · [관계 특징 및 HPM-Rel](final_project/standard_capture/hpm_relation_study.py) · [최종 파이프라인 공통 처리](final_project/final_pipeline/common.py)

### 실험 흐름: 진단 → 변경 → 결과 → 해석

| 진단 | 변경 | 결과 (세션 A 창 단위) | 해석 및 다음 연구 |
|---|---|---:|---|
| 원좌표는 사람의 자세·방향·위치 변화에 민감 | 몸통 기준 좌표 사용 | 65.2% → 76.5% | 상대 좌표의 이점 확인 |
| 위치만으로 팔 교차·박수를 구별하기 어려움 | 관절 간 거리·각도·방향과 시간 차분 사용 | 76.5% → 88.3% | 관계 표현이 유용함 |
| 일반화 개선 가능성 | 학습 시 좌우 반전 증강 | 관계 MLP 88.3% → 83.9% | 이 데이터에서는 개선되지 않아 최종 미채택 |
| 특징을 관계 모델에서 학습할 가능성 | HPM-Rel 도입 | 1초 기준 83.9% | 모델 구조 변경만으로 항상 좋아지지는 않음 |
| 짧은 창에서 동작의 반복과 전체 흐름이 충분히 보이지 않음 | 동일 중심의 1초 → 2초 창 비교 | 관계 MLP 86.3% → 90.0%; HPM-Rel 83.2% → 90.5% | 더 긴 시간 맥락이 유효함. 검증을 기반으로 최종 설정 확정 |

첫 네 행은 1초 기준 230개 창을 사용하는 검증이며 마지막 행은 동일한 190개 창으로 맞춘 별도 검증이다. 모든 수치는 [저장된 검증 JSON](final_project/results_final/cv/cv_results.json)과 앞서 링크한 시간 창 검증 파일을 근거로 한다.

### 공개 데이터 사전 연구

UTD-MHAD의 상체 7개 행동, 8명, 288개 클립에서 사람 단위 분할을 사용하여 원좌표, 몸통 좌표, 관계 표현, GCN, Attention, HPM-Rel 등을 비교했다. 저장된 사전 실험 E-B1~B6에서 원좌표 기준 모델 66.7%에서 HPM-Rel 평활 속도 및 반전 증강 조건 96.0%까지 개선을 확인했다. 기립 데이터에서 학습한 모델의 착석 전이 실패도 기록했다. 이 결과를 직접 촬영 4클래스의 정확도와 혼합하지 않는다.

사전 실험 기록: [standard_capture/results](final_project/standard_capture/results/) · [전체 실험 기록](final_project/research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md)

## 독자 AI 연구

### HPM-Pose / HPM-Evidence

고정 기하학(육각형 등), 학습형 샘플링, 특징의 차이, 관절 후보 선택과 시간 연속성을 단계적으로 비교했다.

- **E-V17/E-V19:** 동일 탐색 범위에서 학습된 샘플 위치는 넓은 범위의 약한 고정 격자보다 유리했다. 추가 통제에서 학습된 평균 배치로 고정한 조건도 학습형과 유사하여, 입력마다 위치를 바꾸는 적응성 자체의 우위로 결론 내리지 않았다.
- **E-V15 및 val1000:** 초기 FD 연구 모델은 약 5.7만 파라미터의 상체 8관절 추정기이다. COCO 독립 평가에서 정답 박스를 제공한 조건의 PCK@0.1은 48.8%, PCK@0.05는 30.3%였다. MediaPipe full 256 크롭은 각각 41.7%, 32.6%로 검출 실패 처리 방식과 모델 역할이 달라 단순 우열 비교는 할 수 없다.
- **E-V25~E-V29:** 좌우 혼동, 두 관절이 한 위치로 붕괴하는 문제, 접촉 보존, 후보 선택 및 시간 추적 연구를 수행했다. 단순 시간 평활화는 실제 접촉·빠른 동작을 지울 수 있어 선택 단계와 접촉 보존의 균형을 연구했다.
- **E-V38/E-V39:** 넓은 문맥 확보와 후보 재선택, 좌우 반전 추론, 필터 설정을 추가로 비교했다.

### 영상 추적 연구 결과 (행동 분류 평가와 별도)

| 조건 | 좌우 판정 | 잘못된 관절 겹침 | 큰 위치 오류 |
|---|---:|---:|---:|
| E-V38 G, UTD take 3 | 98.18% | 0.9% | 1.5% (필터 전) |
| E-V39 G 기본, UTD take 1 | 98.35% | 0.8% | 1.6% (필터 후) |
| E-V39 G + 반전 추론 + 개선 필터, UTD take 1 | 98.45% | 0.9% | 1.4% (필터 후) |

위 수치는 UTD의 개발 데이터와 Kinect 기준에 대한 연구 결과로, 다른 촬영분의 수치를 직접적인 동등 비교로 해석하지 않는다. E-V39에서 필터 후 떨림은 0.0050 → 0.0034(몸통 단위)로 감소했다. E-V38 G 단일 영상 처리 경로의 기록은 전체 약 14.9ms/프레임, 약 67fps이며 실제 웹캠 지연 또는 3D 전신 성능을 의미하지 않는다. 사람 영역은 외부 모델에 의존하고, 위 측정에서 우수했던 설정이 최종 기말 분류 모델에 채택된 것은 아니다.

원본 수치와 연구 결정은 [EXPERIMENTS_20261209.md](final_project/research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md) 및 [ROADMAP.md](final_project/ROADMAP.md)에 보존되어 있다. 독자 HPM 연구용 가중치·원천 데이터·GPU 환경은 이 레포의 최종 행동분류 재현에 포함된 9개 체크포인트와 별개이며, 모든 연구 실험을 공개 복제본만으로 즉시 재실행할 수 있다고 주장하지 않는다.

## 실시간 Studio

기립 개인/착석 개인 모드를 제공하는 로컬 웹 프로토타입이다. 영상 파일, 사용자가 선택한 웹캠 및 화면/탭 공유를 활용한 움직임 추출과 비교 학습을 목표로 한다.

```bash
# final_project/에서 실행
python web/serve.py
```

브라우저에서 [http://localhost:8000](http://localhost:8000)을 연다. 웹캠 및 화면 공유는 브라우저 권한이 필요하다. 모델 리소스를 불러올 수 있어야 하며, 독자 HPM-Pose 자체가 웹에 배포된 것은 아니다. 기존 MediaPipe를 웹 분석에 사용한다.

기존 RT-V14 측정에서는 유튜브 1인 영상 화면 공유 분석이 약 24.7fps에 도달했다. 브라우저 탭 가림과 재생 조작, 회전 및 관절 가림 등의 문제를 따로 기록했다. 실제 웹캠과 Python 독자 모델 검증, 장시간 안정성 및 다양한 환경에서의 성능은 후속 연구 항목이다.

Python 모션 엔진의 공통 포맷, 웹캠·영상 입력, 추적 옵션, 데이터 저장 규격은 [motion_core README](final_project/motion_core/README.md)를 참고한다. 외부 영상은 사용자 승인 캡처를 이용하고 원본 및 검수 이미지의 공개·배포는 하지 않는다.

## 실패 분석과 한계

최종 관계 특징 MLP의 착석 테스트에서 가장 자주 혼동한 라벨은 **Arm Cross → Clap**이다. Arm Cross의 채점 창 24개 중 11개를 Clap으로 분류했다. 양손의 접근과 팔의 교차·겹침이 비슷한 관계 표현으로 들어갈 수 있다는 해석은 가설이며, 실제 영상과 관절을 대조하여 확인해야 한다.

| 착석 테스트 시각 | 지정 라벨 | 예측 | 추가 분석 |
|---|---|---|---|
| 88.5~93.5초 | Neutral | Clap | 작은 자세 변화·직전 동작의 영향 가능성 확인 |
| 126~131초 | Arm Cross | Clap | 손 접촉과 단순 교차를 구별하는 특징 부족 가능성 |
| 96~101초 | Arm Wave (클래스 밖) | Arm Raise | 미학습 행동을 강제로 기존 클래스로 분류하는 문제 |

출처: [착석 테스트 결과](final_project/results_final/test/B04_test_seated_t1/test_results.json). 이 표의 예측은 구간 내 채점 창의 평균 확률을 바탕으로 하며, 각 순간의 실제 자세를 사람이 검수한 결과라고 단정하지 않는다.

- 직접 촬영 세션이 같은 사람과 방에서 수집되었다. 새로운 수행자, 다른 공간, 실제 휠체어 댄서에 대한 일반화는 미검증이다.
- 평가 기준은 화면에 지시한 시간이며 실제 행동의 경계와 다를 수 있다.
- 네 클래스 밖 행동과 동작 전환을 거절·판정하는 기능이 부족하다.
- 추정 3D 좌표는 실제 측정된 3D 모션캡처 정답이 아니다. 빠른 회전, 팔 교차, 가림 및 깊이 추정에 오류가 생길 수 있다.
- HPM-Pose의 좌우 판정 정확도, 관절 위치 오차, 분류 정확도는 서로 다른 지표이다.
- 중심 시간 기준 2초 창은 앞뒤 시간 정보를 이용하므로 오프라인 분류 평가이다. 실제 실시간 인과적 추론에서는 과거 창을 이용하고 추론 지연을 별도 측정해야 한다.

## 후속 연구

1. 다양한 수행자·촬영 조건에서 착석·휠체어 움직임 데이터를 추가하고 사람 단위 독립 평가를 구성한다.
2. 30개 카탈로그를 기반으로 행동별 독립 영상 및 손·전신 관절 데이터를 확보하고, 미학습 행동 감지와 복합 안무의 시간 분절을 연구한다.
3. HPM-Pose의 빠른 움직임, 올라간 손목, 가려진 관절 및 접촉 보존을 개선하고 실제 영상과 웹캠에서 동일 조건의 지연·정확도를 측정한다.
4. HPM-Phase를 실제 춤의 박자와 시간 정렬에 검증한다.
5. 같은 음악의 기립·착석 대응 모션을 확보해 HPM-Translate 연구를 진행한다. 단순히 하체를 제거하거나 고정하는 대신 리듬·방향·강도·표현 및 개인별 움직임 가능 범위를 고려하여 유지·변형·재분배·대체할 행동을 탐색한다. 자세한 내용은 [HPM-Translate 설계](final_project/docs/HPM_TRANSLATE_DESIGN.md)를 참고한다.

## 저장소 구조 및 연구 기록

```text
ACCESS-DANCE/
├── README.md
├── requirements.txt
└── final_project/
    ├── final_pipeline/      # 최종 4클래스 재현 코드(s1~s5)
    │   └── models/          # 기준·최종·HPM-Rel 체크포인트, 각 3시드
    ├── data/own_keypoints/  # 20261220_A, 20261220_B의 추정 관절과 라벨
    ├── results_final/      # 검증 결과, 테스트 결과, 혼동 행렬, 타임라인
    ├── scripts/            # 교수님 p1~p4 및 초기 연구 코드
    ├── standard_capture/   # 30개 행동 카탈로그와 공개 데이터 사전 실험
    ├── access_dance_final/  # 행동 판독 및 라벨링 연구
    ├── research_foundation/ # 독자 관절 추정 및 추가 실험
    ├── motion_core/         # 공통 모션 형식, 후처리, 실시간 추적·시간 정렬
    ├── web/                # ACCESS DANCE Studio 로컬 웹
    ├── docs/               # 데이터 수집·모델 I/O·변환 연구 설계
    ├── report_final/       # 최종 기술 보고서 PPTX
    └── ROADMAP.md
```

### 주요 문서

- [최종 보고서 PPTX](final_project/report_final/ACCESS_DANCE_Final_Report.pptx) (E-class에는 같은 내용의 PDF를 제출)
- [전체 연구 로드맵](final_project/ROADMAP.md)
- [독자 AI 전체 실험 기록](final_project/research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md)
- [최종 행동 분류 모델 메타데이터](final_project/final_pipeline/models/models.json)
- [표준 데이터 수집 및 평가 가이드](final_project/standard_capture/README.md)
- [모션 처리 엔진](final_project/motion_core/README.md)

최종 기말 제출에서는 제공된 보고서 템플릿에 실험 근거, 정확도 및 실패 분석을 정리하며, 원본·데모 영상은 E-class 제출용으로 로컬에서 관리한다. 본 레포의 빠른 실행 절차는 공개된 관절 데이터와 최종 4클래스 학습 모델의 재현을 우선한다.

### 제출 직전 정리 (2026-12-20)

- `requirements.txt`의 `pillow`와 `imageio-ffmpeg`는 데모 영상(`s5_demo.py`)에만 쓴다.
- 원본·데모 MP4는 E-class로만 제출하며 레포에 넣지 않는다.
- AI 도구 사용: Claude(코드·실험·보고서 초안), ChatGPT(README·검수·데모 및 제출용 보고서 보완). 실험 수치와 원본 데이터는 도구가 바꾸지 않았다.
