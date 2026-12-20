# ACCESS DANCE — 착석 댄스 상체 동작 인식

AI & Machine Learning 기말 프로젝트.

ACCESS DANCE는 하체를 쓰기 어려운 사람도 춤을 배우고 즐길 수 있게 하려는 연구다. 이 레포의 기말 제출 범위는 그 첫 단계인
**앉아서 추는 춤의 상체 동작 4가지(Clap / Arm Cross / Arm Raise / Neutral)를 MediaPipe 3D 관절에서 분류하는 것**이다.
제공된 베이스라인 MLP와, 입력을 바꾼 최종 모델을 같은 데이터·같은 분할에서 비교한다.

- 학습·검증: 직접 촬영한 착석 영상 20편(클래스당 서로 다른 영상 5편), 영상 단위 5겹 분할
- 테스트: 다른 세션에서 직접 촬영한 150초 연속 영상 2편(착석, 기립). 학습·검증에 쓰지 않았다
- 원본 영상과 데모 영상은 이 레포에 없다. 관절 좌표(`.npz`)와 라벨(`labels.csv`)만 있다

아래 1~4가 기말 과제의 실행 안내이고, 그 뒤는 실험 조건, 한계, 그리고 이 분류기가 속한 전체 연구에 대한 설명이다.

---

## 1. Python 버전과 설치

Python 3.10.

```bash
pip install -r requirements.txt
```

`requirements.txt`는 **최종 분류 파이프라인(`final_project/final_pipeline/`)용**이다. 아래 명령은 모두 `final_project/` 폴더에서 실행한다.
학습과 평가는 CPU로 돌아간다(각 몇 분 이내).

```bash
cd final_project
```

## 2. 학습 명령

```bash
python final_pipeline/s2_compare.py                                                   # 검증 비교: 베이스라인, 통제, 입력·구조 변경 (E-S1~S5)
python final_pipeline/s2_compare.py --models rel hpmrel --span 1.0 --margin 1.0 --tag cv_span_1.0   # 창 길이 실험 (E-S6)
python final_pipeline/s2_compare.py --models rel hpmrel --span 2.0 --margin 1.0 --tag cv_span_2.0
python final_pipeline/s3_train.py                                                     # 테스트할 모델 학습 → final_pipeline/models/*.pth
```

## 3. 데모 실행 방법

```bash
python final_pipeline/s4_test.py     # 테스트 영상(관절)에서 0.5초마다 예측, 채점, 혼동 행렬, 타임라인 → results_final/test/
python final_pipeline/s5_demo.py     # 데모 MP4: 테스트 영상 옆에 예측 라벨·클래스별 확률·정답 여부 표시 (약 1분 45초) → results_final/demo/
```

`s4_test.py`는 레포에 있는 관절 파일과 저장된 모델만으로 실행된다.
`s5_demo.py`는 원본 테스트 영상(`data/own_recordings/20261220_B/B04_test_seated_t1.mp4`)이 있어야 한다. 영상은 레포에 없다.
데모는 화면이 동작을 지시한 19개 구간(클래스 16개 + 클래스 밖 3개)을 원래 순서대로 보여 주고, 구간 사이의 대기 시간만 잘라 낸다.

## 4. 결과 요약

창 단위 정확도. 검증 = 묶음 A의 영상 단위 5겹, 테스트 = 묶음 B(처음 보는 영상, 채점 창 104개).

| 모델 | 입력 | 검증 | 착석 테스트 (구간 / 창) | 기립 테스트 (구간 / 창) |
|---|---|---|---|---|
| 베이스라인 (제공 ActionMLP) | 원좌표 33관절, 30프레임 | 65.2% | 3/16 · 26.0% | 10/16 · 51.0% |
| **최종** (같은 MLP 형태) | 관계 특징 46차원, 2초 창 | 90.0% | 14/16 · 76.9% | 15/16 · 95.2% |
| HPM-Rel (비교용) | 몸통 기준 13관절, 2초 창 | 90.5% | 14/16 · 88.5% | 16/16 · 94.2% |

- 최종 모델은 테스트를 열기 전에 검증 결과만으로 정했다. 테스트에서는 HPM-Rel이 더 높았지만 바꾸지 않았다.
- 가장 자주 헷갈린 쌍은 Arm Cross → Clap이다(착석 테스트 24개 창 중 11개).
- 클래스 밖 동작(Side Reach, Arm Wave, Torso Twist)은 모두 네 클래스 중 하나로 불린다.
- 한 사람이 한 방에서 찍은 데이터다. 다른 사람에 대한 성능은 확인하지 못했다.

| 베이스라인 (착석 테스트) | 최종 모델 (착석 테스트) |
|---|---|
| ![baseline](final_project/results_final/test/B04_test_seated_t1/confusion_baseline.png) | ![final](final_project/results_final/test/B04_test_seated_t1/confusion_final.png) |

착석 테스트 150초의 지시(맨 위)와 모델별 예측:

![timeline](final_project/results_final/test/B04_test_seated_t1/timeline.png)

자세한 수치와 그림은 `final_project/results_final/`에, 실험 과정은 보고서에 있다.

## 재실행 순서

`s1 → s2 → s3 → s4 → s5`

| 단계 | 스크립트 | 하는 일 | 제공 코드와의 대응 |
|---|---|---|---|
| s1 | `final_pipeline/s1_extract.py` | 영상 → MediaPipe 3D 관절 + 라벨 (**영상 필요**) | p1 |
| — | `final_pipeline/common.py` | 창 자르기, 입력 만들기, 모델 | p1_2, p2 |
| s2 | `final_pipeline/s2_compare.py` | 영상 단위 5겹 검증 비교 | p3 |
| s3 | `final_pipeline/s3_train.py` | 모델 학습·저장 | p3 |
| s4 | `final_pipeline/s4_test.py` | 테스트 채점, 혼동 행렬 | p4 |
| s5 | `final_pipeline/s5_demo.py` | 데모 영상 (**영상 필요**) | p4 |

영상이 없으면 s1과 s5는 건너뛰고 `s2 → s3 → s4`만 실행하면 된다. 관절 파일은 `final_project/data/own_keypoints/`에 들어 있다.

저장된 모델(`final_pipeline/models/`)로 `s4_test.py`를 실행하면 보고서와 같은 숫자가 나온다
(Python 3.10.22 · torch 2.8.0 · numpy 1.26.4와 Python 3.13 · torch 2.16 · numpy 2.5에서 예측이 일치함을 확인).
`s2`·`s3`로 다시 학습하면 torch 버전에 따라 소수점 수준의 차이가 날 수 있다.

저장된 모델 9개 = 3종 × 시드 3개. `final_seed*.pth`가 **최종 모델**, `baseline_seed*.pth`가 제공 베이스라인, `hpmrel_seed*.pth`가 비교용이다. 예측은 시드 3개의 확률 평균이다.

---

## 비교 조건 (무엇이 같고 무엇이 다른가)

| | 베이스라인 | 최종 모델 |
|---|---|---|
| 입력 | `(30, 99)` 연속 30프레임 × 원좌표 33관절 | `(30, 46)` 2초를 30스텝으로 보간 × 관계 특징 |
| 모델 | 제공 ActionMLP (2970→128→64→4) | 같은 MLP 형태 (1380→128→64→4) |
| Epoch / 학습률 | 30 / 0.001 | 30 / 0.001 |
| Batch | 16 | 32 |
| 입력 표준화 | 없음 | 특징별 표준화 |
| 검증 창 수 | 230개 (1초 창) | 190개 (2초 창) |
| 테스트 창 수 | 104개 | 104개 (같은 창) |

베이스라인과 최종 모델은 입력만이 아니라 학습 방식(보간, 표준화, batch)도 다르다. 그 영향을 분리하려고 **통제 실험**을 넣었다:
같은 원좌표 33관절에 최종 모델과 같은 학습 방식만 적용하면 검증 61.7%로, 베이스라인(65.2%)보다 오르지 않는다.
따라서 그 뒤의 향상(몸통 기준 좌표 76.5%, 관계 특징 88.3%)은 학습 방식이 아니라 입력 표현에서 온 것이다.
검증의 65.2%와 90.0%는 창 수가 달라 엄밀히 같은 조건이 아니다. 같은 창으로 잰 비교는 테스트(26.0% 대 76.9%)다.

## 라벨: 전체 30개와 최종 4개

- 연구용으로 정의한 상체 동작 라벨은 **30개**다: `final_project/standard_capture/catalog_30.json`,
  `final_project/access_dance_final/annotations/label_definitions.csv`.
- 이 중 "클래스당 서로 다른 영상 5편"을 직접 촬영으로 채운 **4개**(Clap, Arm Cross, Arm Raise, Neutral)만 최종 분류기에 썼다.
  나머지 26개는 지운 것이 아니라 데이터가 아직 없는 확장용 라벨이다.
- 4개를 고른 이유: Clap과 Arm Cross는 앞 실험에서 가장 자주 헷갈린 쌍, Arm Raise는 착석 안무에서 가장 많이 나온 동작,
  Neutral은 지원하지 않는 동작을 걸러내지 못한 문제(E-T1) 때문이다.

## 데이터와 라벨의 한계

- 직접 촬영: 2026-12-20, 웹캠, 본인 한 명. 묶음 A(20편)는 학습·검증, 묶음 B(2편)는 테스트. 테스트는 다른 세션에서 찍었지만 같은 사람·같은 방이다.
- 라벨은 **화면이 동작을 지시한 시각**(`labels.csv`의 `scripted (prompt times)`)이다. 프레임마다 사람이 검수한 정답이 아니다.
  착석 테스트의 88.5~93.5초 Neutral 구간은 관절 좌표상 가만히 있지 않았던 것으로 보인다.
- 공개 데이터 UTD-MHAD는 입력·구조를 고르는 사전 실험(E-A, E-B)에만 썼고, 최종 분류기의 학습에는 쓰지 않았다.
- 재활·임상 데이터는 쓰지 않는다(`final_project/standard_capture/DATA_POLICY.md`).

## 실패한 구간 (착석 테스트, 최종 모델)

| 구간 | 지시 | 예측 | 메모 |
|---|---|---|---|
| 126~131초 | Arm Cross | Clap (확신도 0.98) | 교차는 관절에 기록돼 있었지만 다른 구간보다 빠르고 작게 췄다 |
| 88.5~93.5초 | Neutral | Clap | 세 모델 모두 틀림. 지시와 실제 수행이 다른 것으로 보임 |
| 96~101초 | Arm Wave (클래스 밖) | Arm Raise (0.999) | 학습하지 않은 동작을 거부하지 못한다 |

---

## 전체 연구에서 이 분류기의 위치

기말 분류기는 더 큰 연구의 한 부분이다. 아래 모듈은 **완성도가 서로 다르고, 대부분 최종 분류 파이프라인에 들어 있지 않다.**

```text
ACCESS DANCE                                                              (경로는 final_project/ 기준)
├── 행동 인식 (기말 제출)   MediaPipe 3D 관절 → 관계 특징 → MLP          final_pipeline/
├── HPM-Rel                 관절 쌍 관계를 학습하는 행동 인식 구조        standard_capture/hpm_relation_study.py
├── HPM-Pose                독자 2D 관절 추정 모델 (연구용)               research_foundation/
├── HPM-Live                영상·웹캠 공용 실시간 엔진                    motion_core/live.py
├── HPM-Phase               안무 비교와 시간 정렬                         motion_core/phase.py
├── HPM-Translate           기립 → 착석 안무 재해석 (후속 연구)           docs/HPM_TRANSLATE_DESIGN.md
└── ACCESS DANCE Studio     브라우저에서 영상·웹캠·화면 공유 분석         web/
```

| 모듈 | 상태 | 확인된 것 | 확인되지 않은 것 |
|---|---|---|---|
| 행동 인식 (최종) | 기말 제출 | 위 결과 표 | 다른 사람, 다른 방 |
| HPM-Rel | 비교용으로 테스트 | UTD 7클래스 96.0%(원좌표 66.7%), 착석 테스트 88.5% | 시드에 따라 검증 정확도가 4~6%p 흔들림 |
| HPM-Pose | 연구 모델, 분류기 입력으로 쓰지 않음 | 아래 표 | 웹캠, 다른 환경, 전신·3D |
| HPM-Live | 구현, 영상 파일로 측정 | UTD 영상 216개 처리 | PC 웹캠 실측, 장시간 안정성 |
| HPM-Phase | 구현 | UTD 관절로 시간 정렬 확인 | 실제 춤 영상 |
| HPM-Translate | 규칙 기반 시제품(V0.1)과 설계 문서 | 자체 시험 | 착석·휠체어 댄서 검증. 학습 모델이 아니다 |
| Studio | 구현 | 모의 테스트, 화면 공유 실측 2회 | PC 웹캠 실측 |

### 독자 관절 추정 연구 (HPM-Pose) 요약

| 항목 | 결과 | 조건 |
|---|---|---|
| 독립 평가 PCK@0.1 | HPM 48.8 ± 0.8, MediaPipe 41.7 | 한 번만 연 평가셋(923장). HPM은 정답 사람 박스를 받고, MediaPipe는 못 찾은 사람을 오답 처리. 찾은 사람만 보면 MediaPipe 60.4 |
| 좌우 판정 (G 모델) | 98.18% | UTD 영상 216개, Kinect 추정 관절 기준, 상체 8관절 2D, 사람 박스는 MediaPipe |
| 좌우 판정 (G + 반전 추론 + 필터) | 98.45% | 위와 같은 조건, 모델 선택에 쓴 개발 데이터 |
| 거짓 관절 겹침 | 0.9% | 위와 같음 |
| 큰 위치 오류 (8관절) | 1.5%, MediaPipe 0.5% | 박스 긴 변의 20%를 넘게 벗어난 비율 |
| 처리 속도 | 약 67fps | 저장된 영상, GPU, 엔진 단독. 웹캠 전체 시스템 값이 아니다 |

좌우 판정 98%는 "왼쪽·오른쪽을 맞게 고른 비율"이지 관절 위치 정확도가 아니다. 큰 위치 오류는 아직 MediaPipe의 약 3배라서,
기말 분류기의 입력은 MediaPipe로 두었다. 실험 과정 전체는
[`EXPERIMENTS_20261209.md`](final_project/research_foundation/data_rebuild/audit_20261209/EXPERIMENTS_20261209.md)(진단 → 바꾼 것 → 결과 → 해석 형식, 2,000줄 이상)와
[`ROADMAP.md`](final_project/ROADMAP.md)에 있다.

### Studio 실행

```bash
cd final_project
python web/serve.py        # http://localhost:8000 (카메라·화면 공유는 localhost에서만 동작)
```

### 전체 연구 환경

HPM 관련 코드(`research_foundation/`, `motion_core/`)는 `final_project/environment.yml`의 conda 환경에 PyTorch(GPU)를 더한 환경에서 개발했다.
이 부분은 기말 재현 범위가 아니며, 공개 데이터셋(COCO, UTD-MHAD 등)과 `.pt` 가중치는 레포에 없다.
파일 이름에 `.bak_날짜`가 붙은 것은 이전 버전을 보존한 것이고, 현재 코드는 그 접미사가 없는 파일이다.

## 폴더

```
final_project/
  final_pipeline/        최종 파이프라인 (s1~s5, common.py, models/)
  data/own_keypoints/    직접 촬영 영상의 관절(.npz)과 라벨(labels.csv): 20261220_A = 학습·검증, 20261220_B = 테스트
  results_final/         검증(cv*)·테스트(test) 결과, 혼동 행렬, 타임라인
  scripts/               제공된 p1~p4 (베이스라인 ActionMLP는 p3_train_mlp.py)
  standard_capture/      공개 기립 데이터(UTD-MHAD) 사전 실험 E-A, E-B의 코드와 결과, 30개 라벨 목록
  research_foundation/   독자 관절 추정 모델 연구와 실험 기록
  motion_core/, web/     실시간 엔진과 Studio
```

## 한계와 다음 단계

- 한 사람·한 방·한 카메라. 다른 사람과 세션을 늘린 데이터가 먼저다.
- 클래스 밖 동작을 거부하지 못한다 → Unknown 클래스.
- 검증 영상이 20편이라 모델 순위가 테스트에서 뒤집혔다 → 데이터를 늘린 뒤 HPM-Rel을 다시 비교.
- 예측은 앞뒤 1초를 보는 오프라인 방식이다 → 실시간 지연 측정.
- 장기 목표는 기립 안무를 착석 안무로 재해석하는 연구(HPM-Translate)다.

## 데이터 출처

- 직접 촬영: 본인, 2026-12-20, 웹캠. 촬영 도구는 `final_project/research_foundation/data_rebuild/own_capture.py`
- 사전 실험에만 사용: UTD-MHAD (https://personal.utdallas.edu/~kehtar/UTD-MHAD.html)
